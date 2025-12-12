import re
import io
import os
from datetime import datetime
from dateutil import parser as dateparser
import pandas as pd
import streamlit as st
import plotly.express as px

try:
    import openai
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

LOG_PATTERNS = [

    r"\[(?P<ts>[^\]]+)\]\s*(?P<msg>.*)",
    r"(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:?\d{2})?)\s+(?P<msg>.*)",
    r"(?P<ts>\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+(?P<msg>.*)",
]

def parse_lines_to_events(text, default_year=None):

    events = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        matched = False
        for pat in LOG_PATTERNS:
            m = re.match(pat, line)
            if m:
                ts_text = m.group('ts')
                msg = m.group('msg').strip()
                ts = None
                try:
                    ts = dateparser.parse(ts_text, default=datetime(default_year or datetime.now().year,1,1))
                except Exception:
                    ts = None
                events.append({'timestamp': ts, 'message': msg, 'raw': line})
                matched = True
                break
        if not matched:
            dt_match = re.search(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}", line)
            if dt_match:
                ts_text = dt_match.group(0)
                try:
                    ts = dateparser.parse(ts_text)
                except Exception:
                    ts = None
                rest = line.replace(ts_text, '').strip()
                events.append({'timestamp': ts, 'message': rest or line, 'raw': line})
            else:
                events.append({'timestamp': None, 'message': line, 'raw': line})
    events_with_ts = [e for e in events if e['timestamp'] is not None]
    events_without_ts = [e for e in events if e['timestamp'] is None]
    events_with_ts.sort(key=lambda x: x['timestamp'])
    return events_with_ts + events_without_ts

EVENT_KEYWORDS = {
    'login': ['logged in', 'login', 'signed in', 'authentication successful', 'session opened'],
    'logout': ['logged out', 'logout', 'session closed'],
    'file_deleted': ['deleted', 'remove file', 'rm ', 'file removed', 'delete file'],
    'file_created': ['created file', 'new file', 'file created'],
    'usb': ['usb', 'mass storage', 'usb-storage', 'usb device', 'usb0'],
    'network': ['connection', 'connect', 'disconnected', 'established', 'ip', 'ssh', 'ftp', 'http'],
    'process': ['started', 'stopped', 'killed', 'process'],
}

def classify_event(msg):
    msg_low = msg.lower()
    labels = []
    for label, keys in EVENT_KEYWORDS.items():
        for k in keys:
            if k in msg_low:
                labels.append(label)
                break
    if not labels:
        labels = ['other']
    return labels


def call_openai_llm_for_interpretation(events, openai_api_key=None, model='gpt-4o-mini'):

    if not OPENAI_AVAILABLE:
        return None
    if openai_api_key:
        openai.api_key = openai_api_key
    if not openai.api_key:
        return None

    lines = []
    for e in events:
        ts = e['timestamp'].isoformat() if e['timestamp'] is not None else 'NO_TS'
        lines.append(f"[{ts}] {e['message']}")
    prompt = (
        "You are a digital forensics assistant. For each log line below, provide a short interpretation  and a severity guess  if appropriate. Reply in JSON array matching the order.\n\nLogs:\n"+
        "\n".join(lines)
    )
    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role":"system","content":"You are concise forensic assistant."},
                      {"role":"user","content":prompt}],
            temperature=0.0,
            max_tokens=800
        )
        text = resp['choices'][0]['message']['content']
        import json
        try:
            parsed = json.loads(text)
            return parsed
        except Exception:
            return text
    except Exception as ex:
        st.warning(f"OpenAI request failed: {ex}")
        return None


st.set_page_config(page_title="Incident Timeline Reconstructor", layout='wide')
st.title("AI-based Incident Timeline Reconstruction")

with st.sidebar:
    st.header("Настройки")
    api_key_input = st.text_input("OpenAI API Key (опционально)", type='password')
    year_guess = st.number_input("If logs have no year, assume year:", value=datetime.now().year)
    use_llm = st.checkbox("Use OpenAI LLM for interpretations", value=False)
    uploaded_file = st.file_uploader("Upload log file (.txt/.log) or multiple", accept_multiple_files=True)
    paste_area = st.text_area("Or paste logs here (overrides uploaded)")
input_text = ''
if paste_area and paste_area.strip():
    input_text = paste_area
elif uploaded_file:
    parts = []
    for f in uploaded_file:
        try:
            s = f.read().decode('utf-8', errors='ignore')
        except Exception:
            try:
                s = f.read().decode('cp1251', errors='ignore')
            except Exception:
                s = ''
        parts.append(s)
    input_text = '\n'.join(parts)

if not input_text:
    st.info('Загрузите файл с логами или вставьте текст в поле слева, чтобы начать.')
else:
    events = parse_lines_to_events(input_text, default_year=int(year_guess))
    for e in events:
        e['labels'] = classify_event(e['message'])

    df = pd.DataFrame([{ 'timestamp': e['timestamp'], 'message': e['message'], 'labels': ','.join(e['labels']) } for e in events])

    st.subheader('Parsed events')
    st.dataframe(df)

    llm_result = None
    if use_llm and OPENAI_AVAILABLE:
        key_to_use = api_key_input.strip() or os.getenv('OPENAI_API_KEY')
        if not key_to_use:
            st.warning('OpenAI key not provided. Set it in sidebar or in OPENAI_API_KEY env var.')
        else:
            with st.spinner('Calling OpenAI to annotate events...'):
                llm_result = call_openai_llm_for_interpretation(events, openai_api_key=key_to_use)
            st.write('LLM result:')
            st.code(str(llm_result))
    elif use_llm and not OPENAI_AVAILABLE:
        st.warning('OpenAI python library not installed. LLM call disabled.')

    # ----------------------------------------------
    # GANTT TIMELINE (HORIZONTAL BARS)
    # ----------------------------------------------
    st.subheader("Gantt Timeline Visualization")

    df_plot = df.copy()

    # FIX: привести timestamp к datetime
    df_plot['timestamp'] = pd.to_datetime(df_plot['timestamp'], errors='coerce')

    # оставить только строки с корректным временем
    df_plot = df_plot[df_plot['timestamp'].notnull()].copy()

    if not df_plot.empty:

        df_plot["start"] = df_plot["timestamp"]
        df_plot["end"] = df_plot["timestamp"] + pd.Timedelta(seconds=1)

        fig = px.timeline(
            df_plot,
            x_start="start",
            x_end="end",
            y="labels",
            color="labels",
            hover_data=["message", "timestamp"],
            title="Incident Timeline (Gantt Style)"
        )

        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=500, margin=dict(l=40, r=40, t=40, b=20))

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No timestamps found to build Gantt timeline.")

    if st.button('Generate text report'):
        report_lines = []
        report_lines.append('Incident Timeline Report')
        report_lines.append('=======================')
        for e in events:
            ts = e['timestamp'].strftime('%Y-%m-%d %H:%M:%S') if e['timestamp'] is not None else 'NO_TIMESTAMP'
            labels = ','.join(e['labels'])
            report_lines.append(f"[{ts}] ({labels}) {e['message']}")
        if isinstance(llm_result, str):
            report_lines.append('\nLLM interpretation:')
            report_lines.append(llm_result)
        elif isinstance(llm_result, list):
            report_lines.append('\nLLM interpretations per event:')
            for idx, item in enumerate(llm_result):
                report_lines.append(f"{idx+1}. {item}")
        report_text = '\n'.join(report_lines)
        st.download_button('Download report (.txt)', report_text, file_name='incident_report.txt', mime='text/plain')

    st.markdown('---')
    st.markdown('Tips:\n- Попробуйте разные логи и форматирование.\n- При необходимости расширьте `LOG_PATTERNS` под ваши форматы.')


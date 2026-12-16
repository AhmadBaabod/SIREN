import datetime
import streamlit as st
from event_log import add_event, render_event_log

st.title("Event log test")

if st.button("Simulate 10 windows"):
    fake = [(0.02, 0.1, "NO ALERT"), (0.95, 0.9, "ALERT"), (0.97, 0.9, "ALERT"),
            (0.03, 0.1, "NO ALERT"), (0.01, 0.0, "NO ALERT"), (0.92, None, "ALERT"),
            (0.94, None, "ALERT"), (0.96, None, "ALERT"), (0.04, 0.0, "NO ALERT"),
            (0.02, 0.0, "NO ALERT")]
    for siren, cam, decision in fake:
        add_event(datetime.datetime.now().strftime("%H:%M:%S"), siren, cam, decision)

render_event_log()

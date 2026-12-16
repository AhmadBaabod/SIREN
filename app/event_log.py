import pandas as pd
import streamlit as st

COLUMNS = ["time", "siren_confidence", "camera_confidence", "decision"]


def _state():
    if "event_log" not in st.session_state:
        st.session_state.event_log = []
        st.session_state.last_decision = "NO ALERT"
    return st.session_state


def add_event(time, siren_conf, camera_conf, decision):
    """Call once for every processed window.
    An alert is logged only when it starts, so each alert appears once."""
    s = _state()
    if decision == "ALERT" and s.last_decision != "ALERT":
        s.event_log.append({
            "time": time,
            "siren_confidence": round(float(siren_conf), 3),
            "camera_confidence": None if camera_conf is None else round(float(camera_conf), 3),
            "decision": decision,
        })
    s.last_decision = decision


def render_event_log():
    s = _state()
    df = pd.DataFrame(s.event_log, columns=COLUMNS)
    st.subheader("Event log")
    st.dataframe(df)
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="event_log.csv", mime="text/csv")

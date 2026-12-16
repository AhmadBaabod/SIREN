# App · alert event log (Student 1, Omar Abdulkarim)

A Streamlit event log for the alert screen. It records one row each time the decision turns into
`ALERT` (time, siren confidence, camera confidence, decision), shows the table, and lets you
download it as `event_log.csv`.

| File | What it is |
|---|---|
| `event_log.py` | `add_event(time, siren_conf, camera_conf, decision)` and `render_event_log()` |
| `demo_event_log.py` | a small test that simulates 10 windows |

```bash
pip install streamlit pandas
streamlit run app/demo_event_log.py
```

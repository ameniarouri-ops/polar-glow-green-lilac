#!/bin/sh
# Bring the SmartMove Streamlit dashboard back on the preview port.
if curl -sf -o /dev/null --max-time 2 http://127.0.0.1:8080/_stcore/health; then
  exit 0
fi
cd /workspace/smartmove
nohup /workspace/smartmove/.venv/bin/python -m streamlit run app/streamlit_app.py \
  --server.port 8080 \
  --server.address 0.0.0.0 \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false \
  --browser.gatherUsageStats false \
  > /tmp/streamlit.log 2>&1 &
i=0
while [ "$i" -lt 40 ]; do
  if curl -sf -o /dev/null --max-time 1 http://127.0.0.1:8080/_stcore/health; then
    exit 0
  fi
  i=$((i + 1))
  sleep 0.5
done
exit 0

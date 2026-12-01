#!/usr/bin/env bash
set -e
python -m src.bootstrap
exec streamlit run app.py --server.address=0.0.0.0 --server.port=8501

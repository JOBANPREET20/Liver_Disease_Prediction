.PHONY: install train train-fast test app clean

install:
	pip install -r requirements.txt

train:
	python -m src.train

train-fast:
	python -m src.train --fast --output-dir /tmp/fast_run

test:
	pytest -q

app:
	streamlit run app.py

clean:
	rm -rf /tmp/fast_run .pytest_cache **/__pycache__

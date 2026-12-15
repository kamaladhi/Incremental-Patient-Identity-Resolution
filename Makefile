.PHONY: install serve ui test generate split data generate-late db-init load db-indexes train predict-dev analyze-dev bootstrap-history

install:
	python -m pip install -r requirements.txt

serve:
	python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

ui:
	streamlit run ui/workbench.py

test:
	python -m pytest -q

generate:
	python -m data.generate

split:
	python -m data.split

data: generate split

generate-late:
	python -m data.generate_late

db-init:
	python -m db.init

load:
	python -m data.load --split train

db-indexes:
	python -m db.create_indexes

train:
	python -m app.matching.train

predict-dev:
	python -m eval.predict --split dev

analyze-dev:
	python -m eval.error_analysis --split dev

bootstrap-history:
	python -m db.bootstrap_history

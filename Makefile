pytest:
	pytest --cov-report term --cov=app ./tests

pre-commit:
	pre-commit run --all-files

clean:
	find . | grep -E "(__pycache__|\.pyc|\.pyo)" | xargs rm -rf
	find . | grep -E ".pytest_cache" | xargs rm -rf
	find . | grep -E ".ipynb_checkpoints" | xargs rm -rf
	rm -rf .coverage

ruff-check:
	ruff check --fix .

ruff-format:
	ruff format .

ruff: ruff-check ruff-format

run:
	python main.py

ops: pytest pre-commit clean ruff

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f

lint:
	ruff check src tests eval ingest dashboard

test:
	pytest -m "not integration"

test-all:
	pytest

eval:
	python -m eval.run_eval

migrate:
	python -c "import pathlib, os, psycopg; conn = psycopg.connect(os.environ['SUPABASE_DB_URL']); conn.autocommit = True; [conn.cursor().execute(p.read_text()) for p in sorted(pathlib.Path('supabase/migrations').glob('*.sql'))]; conn.close(); print('migrated', *[p.name for p in sorted(pathlib.Path('supabase/migrations').glob('*.sql'))])"

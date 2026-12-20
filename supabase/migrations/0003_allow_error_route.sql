-- 0003: relax requests.route CHECK to admit 'error' (routes_ask.py logs it
-- on LLM/embed failure before re-raising; without this 'error' violates the
-- CHECK and the 503 path dies in an IntegrityError -> 500, no row persisted).
ALTER TABLE public.requests DROP CONSTRAINT IF EXISTS requests_route_check;
ALTER TABLE public.requests ADD CONSTRAINT requests_route_check
  CHECK (route IN ('cache','small','large','error'));

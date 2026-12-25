-- One row per model attempt, for the AI monitoring panel. Holds counts and
-- timings only: no prompts and no answers.
create table public.llm_calls (
  id bigint generated always as identity primary key,
  workspace_id uuid not null references public.workspaces on delete cascade,
  detail jsonb not null,
  created_at timestamptz not null default now()
);
create index llm_calls_recent on public.llm_calls (workspace_id, id desc);
alter table public.llm_calls enable row level security;
revoke all on public.llm_calls from anon, authenticated;

create function public.fd_llm_log(p_ws uuid, p_rows jsonb) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  if jsonb_array_length(p_rows) > 5 or pg_column_size(p_rows) > 8000 then raise exception 'batch_too_large'; end if;
  insert into public.llm_calls (workspace_id, detail)
  select p_ws, value from jsonb_array_elements(p_rows);
  delete from public.llm_calls where id in (
    select id from public.llm_calls where workspace_id = p_ws order by id desc offset 500);
end $$;

create function public.fd_llm_list(p_ws uuid) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  return coalesce((select jsonb_agg(detail || jsonb_build_object('at', created_at) order by id desc)
                   from public.llm_calls where workspace_id = p_ws), '[]');
end $$;

revoke all on function public.fd_llm_log(uuid, jsonb), public.fd_llm_list(uuid) from public;
grant execute on function public.fd_llm_log(uuid, jsonb), public.fd_llm_list(uuid) to anon, authenticated;

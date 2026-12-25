-- Fraud Desk storage. Tables are closed to API roles; every read and write goes
-- through a function that first checks the caller may use the workspace.
-- A demo workspace is reachable by whoever holds its random id. A workspace
-- with an owner also requires that signed-in user.

create table public.workspaces (
  id uuid primary key default gen_random_uuid(),
  name text not null check (char_length(name) between 1 and 60),
  owner uuid unique,
  threshold real,
  block_threshold real,
  webhook_url text,
  webhook_secret text not null default replace(gen_random_uuid()::text, '-', ''),
  calibration jsonb,
  created_at timestamptz not null default now()
);

create table public.transactions (
  id bigint generated always as identity primary key,
  workspace_id uuid not null references public.workspaces on delete cascade,
  ref text not null,
  at timestamptz not null,
  customer text not null,
  merchant text not null,
  category text not null,
  city text not null,
  home_city text not null,
  device text not null,
  amount numeric not null check (amount > 0),
  online boolean not null,
  usual_amount numeric,
  features jsonb not null,
  score real not null check (score between 0 and 1),
  action text not null check (action in ('approve', 'review', 'block')),
  status text not null check (status in ('auto', 'open', 'approved', 'blocked')),
  rule_hits jsonb not null default '[]',
  truth smallint,
  source text not null default 'api',
  latency_ms real,
  decided_at timestamptz,
  created_at timestamptz not null default now()
);
create index transactions_queue on public.transactions (workspace_id, status, score desc);
create index transactions_customer on public.transactions (workspace_id, customer, at desc);

create table public.events (
  id bigint generated always as identity primary key,
  workspace_id uuid not null references public.workspaces on delete cascade,
  transaction_id bigint references public.transactions on delete set null,
  actor text not null,
  kind text not null,
  detail jsonb not null default '{}',
  created_at timestamptz not null default now()
);
create index events_recent on public.events (workspace_id, id desc);
create index events_transaction on public.events (transaction_id);

create table public.rules (
  id bigint generated always as identity primary key,
  workspace_id uuid not null references public.workspaces on delete cascade,
  name text not null check (char_length(name) between 1 and 80),
  conditions jsonb not null,
  action text not null check (action in ('review', 'block')),
  enabled boolean not null default true,
  created_at timestamptz not null default now()
);
create index rules_workspace on public.rules (workspace_id);

create table public.api_keys (
  id bigint generated always as identity primary key,
  workspace_id uuid not null references public.workspaces on delete cascade,
  prefix text not null,
  hash text not null unique,
  revoked boolean not null default false,
  created_at timestamptz not null default now()
);
create index api_keys_workspace on public.api_keys (workspace_id);

alter table public.workspaces enable row level security;
alter table public.transactions enable row level security;
alter table public.events enable row level security;
alter table public.rules enable row level security;
alter table public.api_keys enable row level security;
revoke all on public.workspaces, public.transactions, public.events, public.rules, public.api_keys
  from anon, authenticated;

create schema if not exists private;

create function private.guard(ws uuid) returns void language plpgsql security definer set search_path = '' as $$
begin
  if not exists (select 1 from public.workspaces w
                 where w.id = ws and (w.owner is null or w.owner = auth.uid())) then
    raise exception 'workspace_not_found';
  end if;
end $$;

create function private.log(ws uuid, txn bigint, actor text, kind text, detail jsonb)
returns void language sql security definer set search_path = '' as $$
  insert into public.events (workspace_id, transaction_id, actor, kind, detail)
  values (ws, txn, left(actor, 60), kind, detail)
$$;

create function private.settings(ws uuid) returns jsonb language sql security definer set search_path = '' as $$
  select jsonb_build_object('id', w.id, 'name', w.name, 'owned', w.owner is not null,
    'threshold', w.threshold, 'block_threshold', w.block_threshold, 'webhook_url', w.webhook_url,
    'webhook_secret', w.webhook_secret, 'calibration', w.calibration)
  from public.workspaces w where w.id = ws
$$;

-- Workspaces ------------------------------------------------------------

create function public.fd_create_workspace(p_name text) returns jsonb
language plpgsql security definer set search_path = '' as $$
declare ws uuid;
begin
  -- Demo workspaces are disposable: drop old ones and cap the creation rate.
  delete from public.workspaces where owner is null and created_at < now() - interval '7 days';
  if (select count(*) from public.workspaces where created_at > now() - interval '1 hour') >= 120 then
    raise exception 'too_many_workspaces';
  end if;
  insert into public.workspaces (name) values (p_name) returning id into ws;
  return private.settings(ws);
end $$;

create function public.fd_my_workspace(p_name text) returns jsonb
language plpgsql security definer set search_path = '' as $$
declare ws uuid;
begin
  if auth.uid() is null then raise exception 'sign_in_required'; end if;
  select id into ws from public.workspaces where owner = auth.uid();
  if ws is null then
    insert into public.workspaces (name, owner) values (p_name, auth.uid()) returning id into ws;
  end if;
  return private.settings(ws);
end $$;

create function public.fd_get_workspace(p_ws uuid) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  return private.settings(p_ws);
end $$;

create function public.fd_update_workspace(p_ws uuid, p_patch jsonb, p_actor text) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  update public.workspaces set
    threshold = case when p_patch ? 'threshold' then (p_patch->>'threshold')::real else threshold end,
    block_threshold = case when p_patch ? 'block_threshold' then (p_patch->>'block_threshold')::real else block_threshold end,
    webhook_url = case when p_patch ? 'webhook_url' then nullif(left(p_patch->>'webhook_url', 500), '') else webhook_url end,
    calibration = case when p_patch ? 'calibration' then nullif(p_patch->'calibration', 'null'::jsonb) else calibration end
  where id = p_ws;
  perform private.log(p_ws, null, p_actor, 'settings', p_patch);
  return private.settings(p_ws);
end $$;

-- Transactions ----------------------------------------------------------

create function private.insert_rows(ws uuid, p_rows jsonb) returns jsonb
language plpgsql security definer set search_path = '' as $$
declare item jsonb; new_id bigint; ids jsonb := '[]';
begin
  if jsonb_array_length(p_rows) > 200 then raise exception 'batch_too_large'; end if;
  for item in select value from jsonb_array_elements(p_rows) loop
    insert into public.transactions (workspace_id, ref, at, customer, merchant, category, city, home_city,
      device, amount, online, usual_amount, features, score, action, status, rule_hits, truth, source, latency_ms)
    values (ws, left(item->>'ref', 60), (item->>'at')::timestamptz, left(item->>'customer', 60),
      left(item->>'merchant', 80), item->>'category', item->>'city', item->>'home_city', left(item->>'device', 60),
      (item->>'amount')::numeric, (item->>'online')::boolean, (item->>'usual_amount')::numeric, item->'features',
      (item->>'score')::real, item->>'action', item->>'status', coalesce(item->'rule_hits', '[]'),
      (item->>'truth')::smallint, coalesce(item->>'source', 'api'), (item->>'latency_ms')::real)
    returning id into new_id;
    ids := ids || to_jsonb(new_id);
    if item->>'action' <> 'approve' then
      perform private.log(ws, new_id, 'system', 'flagged',
        jsonb_build_object('action', item->>'action', 'score', item->'score', 'rules', item->'rule_hits'));
    end if;
  end loop;
  -- Keep a workspace small: the oldest untouched approvals go first.
  delete from public.transactions where id in (
    select id from public.transactions where workspace_id = ws
    order by (status <> 'auto') desc, id desc offset 2000);
  delete from public.events where id in (
    select id from public.events where workspace_id = ws order by id desc offset 3000);
  return ids;
end $$;

create function public.fd_insert_transactions(p_ws uuid, p_rows jsonb) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  return private.insert_rows(p_ws, p_rows);
end $$;

create function public.fd_list_transactions(p_ws uuid, p_status text, p_limit int) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  return coalesce((select jsonb_agg(to_jsonb(t) - 'workspace_id') from (
    select * from public.transactions
    where workspace_id = p_ws and (p_status is null or status = p_status)
    order by case when p_status = 'open' then score end desc nulls last, id desc
    limit least(greatest(p_limit, 1), 2000)) t), '[]');
end $$;

create function private.history(ws uuid, p_customer text, p_limit int) returns jsonb
language sql security definer set search_path = '' as $$
  select coalesce(jsonb_agg(to_jsonb(t) - 'workspace_id' - 'features'), '[]') from (
    select * from public.transactions where workspace_id = ws and customer = p_customer
    order by at desc, id desc limit least(p_limit, 60)) t
$$;

create function public.fd_get_transaction(p_ws uuid, p_id bigint) returns jsonb
language plpgsql security definer set search_path = '' as $$
declare row public.transactions;
begin
  perform private.guard(p_ws);
  select * into row from public.transactions where id = p_id and workspace_id = p_ws;
  if not found then raise exception 'transaction_not_found'; end if;
  return jsonb_build_object(
    'transaction', to_jsonb(row) - 'workspace_id',
    'history', private.history(p_ws, row.customer, 12),
    'events', coalesce((select jsonb_agg(to_jsonb(e) - 'workspace_id' order by e.id)
                        from public.events e where e.transaction_id = p_id), '[]'));
end $$;

create function public.fd_decide(p_ws uuid, p_id bigint, p_decision text, p_actor text, p_note text) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  if p_decision not in ('approved', 'blocked', 'open') then raise exception 'bad_decision'; end if;
  update public.transactions set status = p_decision,
    decided_at = case when p_decision = 'open' then null else now() end where id = p_id and workspace_id = p_ws;
  if not found then raise exception 'transaction_not_found'; end if;
  perform private.log(p_ws, p_id, p_actor, 'decision',
    jsonb_build_object('decision', p_decision, 'note', left(coalesce(p_note, ''), 500)));
end $$;

create function public.fd_add_note(p_ws uuid, p_id bigint, p_actor text, p_note text) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  if not exists (select 1 from public.transactions where id = p_id and workspace_id = p_ws) then
    raise exception 'transaction_not_found';
  end if;
  perform private.log(p_ws, p_id, p_actor, 'note', jsonb_build_object('note', left(p_note, 800)));
end $$;

create function public.fd_audit(p_ws uuid, p_limit int) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  return coalesce((select jsonb_agg(to_jsonb(e) - 'workspace_id') from (
    select e.*, t.ref from public.events e left join public.transactions t on t.id = e.transaction_id
    where e.workspace_id = p_ws order by e.id desc limit least(greatest(p_limit, 1), 200)) e), '[]');
end $$;

create function public.fd_reset(p_ws uuid) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  delete from public.events where workspace_id = p_ws;
  delete from public.transactions where workspace_id = p_ws;
end $$;

-- Rules -----------------------------------------------------------------

create function private.rules(ws uuid) returns jsonb language sql security definer set search_path = '' as $$
  select coalesce(jsonb_agg(to_jsonb(r) - 'workspace_id' order by r.id), '[]')
  from public.rules r where r.workspace_id = ws
$$;

create function public.fd_list_rules(p_ws uuid) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  return private.rules(p_ws);
end $$;

create function public.fd_save_rule(p_ws uuid, p_rule jsonb, p_actor text) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  if p_rule->>'id' is null then
    if (select count(*) from public.rules where workspace_id = p_ws) >= 20 then raise exception 'too_many_rules'; end if;
    insert into public.rules (workspace_id, name, conditions, action, enabled)
    values (p_ws, p_rule->>'name', p_rule->'conditions', p_rule->>'action', coalesce((p_rule->>'enabled')::boolean, true));
  else
    update public.rules set name = p_rule->>'name', conditions = p_rule->'conditions',
      action = p_rule->>'action', enabled = coalesce((p_rule->>'enabled')::boolean, true)
    where id = (p_rule->>'id')::bigint and workspace_id = p_ws;
  end if;
  perform private.log(p_ws, null, p_actor, 'rule_saved', p_rule);
  return private.rules(p_ws);
end $$;

create function public.fd_delete_rule(p_ws uuid, p_id bigint, p_actor text) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  delete from public.rules where id = p_id and workspace_id = p_ws;
  perform private.log(p_ws, null, p_actor, 'rule_deleted', jsonb_build_object('id', p_id));
  return private.rules(p_ws);
end $$;

-- API keys (only the SHA-256 of a key is stored) -------------------------

create function public.fd_create_key(p_ws uuid, p_prefix text, p_hash text, p_actor text) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  if (select count(*) from public.api_keys where workspace_id = p_ws and not revoked) >= 5 then
    raise exception 'too_many_keys';
  end if;
  insert into public.api_keys (workspace_id, prefix, hash) values (p_ws, p_prefix, p_hash);
  perform private.log(p_ws, null, p_actor, 'key_created', jsonb_build_object('prefix', p_prefix));
end $$;

create function public.fd_list_keys(p_ws uuid) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  return coalesce((select jsonb_agg(jsonb_build_object(
    'id', id, 'prefix', prefix, 'revoked', revoked, 'created_at', created_at) order by id desc)
    from public.api_keys where workspace_id = p_ws), '[]');
end $$;

create function public.fd_revoke_key(p_ws uuid, p_id bigint, p_actor text) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform private.guard(p_ws);
  update public.api_keys set revoked = true where id = p_id and workspace_id = p_ws;
  perform private.log(p_ws, null, p_actor, 'key_revoked', jsonb_build_object('id', p_id));
end $$;

create function private.key_workspace(p_hash text) returns uuid
language plpgsql security definer set search_path = '' as $$
declare ws uuid;
begin
  select workspace_id into ws from public.api_keys where hash = p_hash and not revoked;
  if ws is null then raise exception 'bad_api_key'; end if;
  return ws;
end $$;

create function public.fd_key_context(p_hash text, p_customer text) returns jsonb
language plpgsql security definer set search_path = '' as $$
declare ws uuid := private.key_workspace(p_hash);
begin
  if (select count(*) from public.transactions where workspace_id = ws
      and source = 'api' and created_at > now() - interval '1 minute') >= 120 then
    raise exception 'rate_limited';
  end if;
  return jsonb_build_object('workspace', private.settings(ws), 'rules', private.rules(ws),
    'history', private.history(ws, p_customer, 60));
end $$;

create function public.fd_key_insert(p_hash text, p_rows jsonb) returns jsonb
language plpgsql security definer set search_path = '' as $$
begin
  return private.insert_rows(private.key_workspace(p_hash), p_rows);
end $$;

revoke all on schema private from public, anon, authenticated;
revoke all on all functions in schema private from public, anon, authenticated;
do $$
declare f record;
begin
  for f in select p.oid::regprocedure as sig from pg_proc p join pg_namespace n on n.oid = p.pronamespace
           where n.nspname = 'public' and p.proname like 'fd\_%' loop
    execute format('revoke all on function %s from public', f.sig);
    execute format('grant execute on function %s to anon, authenticated', f.sig);
  end loop;
end $$;

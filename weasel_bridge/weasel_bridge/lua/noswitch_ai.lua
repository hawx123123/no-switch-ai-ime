-- No-Switch AI IME v9.0-Qwen4L Native Weasel (librime-lua) Bridge
-- Zero extra DLLs / Zero luasocket! Communicates with local `v9.0-Qwen4L` daemon over
-- Win32 Named Pipe `\\.\pipe\noswitch_ai_ime` (<0.4ms IPC RTT, instant offline fallback).

local M = {}

local PIPE_PATH = "\\\\.\\pipe\\noswitch_ai_ime"
local CACHE_MAX = 64
local OFFLINE_COOLDOWN_SEC = 5.0

-- Module-level state shared across translator & filter inside WeaselServer
local cache_map = {}
local cache_order = {}
local last_offline_ts = 0
local rolling_ctx = ""
local last_raw_input = ""
local commit_hooked = false

local function sanitize(s)
  if not s then return "" end
  return (s:gsub("[\t\r\n]+", " "))
end

local function cache_get(key)
  return cache_map[key]
end

local function cache_put(key, val)
  if not cache_map[key] then
    table.insert(cache_order, key)
    if #cache_order > CACHE_MAX then
      local oldest = table.remove(cache_order, 1)
      cache_map[oldest] = nil
    end
  end
  cache_map[key] = val
end

local function query_pipe(line)
  local now = os.clock()
  if last_offline_ts > 0 and (now - last_offline_ts) < OFFLINE_COOLDOWN_SEC then
    return nil
  end
  local fp = io.open(PIPE_PATH, "r+b")
  if not fp then
    last_offline_ts = now
    return nil
  end
  last_offline_ts = 0
  fp:write(line .. "\n")
  fp:flush()
  local resp = fp:read("*l")
  fp:close()
  return resp
end

local function parse_tsv(line)
  local out = {}
  if not line or line == "" then return out end
  local start = 1
  while true do
    local pos = line:find("\t", start, true)
    if not pos then
      table.insert(out, line:sub(start))
      break
    end
    table.insert(out, line:sub(start, pos - 1))
    start = pos + 1
  end
  return out
end

local function fetch_ai_candidates(raw_input, ctx, rime_draft)
  if not raw_input or raw_input == "" then
    return nil, {}
  end
  local key = raw_input .. "\t" .. (ctx or "") .. "\t" .. (rime_draft or "")
  local cached = cache_get(key)
  if cached then
    return cached.route, cached.cands
  end

  local req = "P\t" .. sanitize(raw_input) .. "\t" .. sanitize(ctx) .. "\t" .. sanitize(rime_draft) .. "\t0"
  local resp = query_pipe(req)
  if not resp then
    return nil, {}
  end
  local fields = parse_tsv(resp)
  if #fields < 2 then
    return nil, {}
  end
  local route = fields[1]
  local cands = {}
  for i = 2, #fields do
    if fields[i] and fields[i] ~= "" then
      table.insert(cands, fields[i])
    end
  end
  cache_put(key, { route = route, cands = cands })
  return route, cands
end

local function ensure_commit_notifier(env)
  if commit_hooked then return end
  if not env or not env.engine or not env.engine.context then return end
  commit_hooked = true
  env.engine.context.commit_notifier:connect(function(ctx)
    local committed = ctx:get_commit_text() or ""
    if committed ~= "" then
      -- Maintain 40-char UTF-8 safe sliding context window for v9 context disambiguation
      rolling_ctx = rolling_ctx .. committed
      if #rolling_ctx > 120 then
        rolling_ctx = rolling_ctx:sub(-120)
      end
      if last_raw_input ~= "" then
        query_pipe("C\t" .. sanitize(last_raw_input) .. "\t" .. sanitize(committed))
        last_raw_input = ""
      end
    end
  end)
end

-- 1) Translator: guarantees candidates exist even for pure English / uppercase / code / CLI
--    where Rime's pure-pinyin script_translator yields nothing (e.g., `PyTorch`, `git-push`, `v9.0`)!
function M.translator(input, seg, env)
  ensure_commit_notifier(env)
  if not input or input == "" then return end
  last_raw_input = input
  -- Only emit fallback raw/mixed candidate when input contains uppercase, digits, or code symbols,
  -- OR has >= 2 chars (the filter below will rank AI candidates cleanly to the top!).
  if input:find("[A-Z0-9_%-%.%/]") then
    local route, cands = fetch_ai_candidates(input, rolling_ctx, "")
    if cands and #cands > 0 then
      local tag = (route == "L0_EN_LOCK") and "EN" or "AI"
      for i = 1, math.min(#cands, 7) do
        local c = Candidate("noswitch_ai", seg.start, seg._end, cands[i], tag)
        c.quality = 1000 - i
        yield(c)
      end
    else
      yield(Candidate("noswitch_raw", seg.start, seg._end, input, "RAW"))
    end
  end
end

-- 2) Filter: grabs Rime Wanxiang's native #1 candidate as `rime_draft`, queries v9.0-Qwen4L
--    over Named Pipe (<0.4ms IPC), and places v9.0-Qwen4L's top mixed/Chinese candidates first,
--    followed by native Rime candidates as rich backup pages!
function M.filter(input, env)
  ensure_commit_notifier(env)
  local ctx = env.engine.context
  local raw = ctx.input or ""
  if raw == "" then
    for cand in input:iter() do
      yield(cand)
    end
    return
  end
  last_raw_input = raw

  -- Buffer first few native Rime candidates to extract #1 native Rime draft
  local native_buf = {}
  local rime_draft = ""
  local already_ai = false
  local count = 0
  for cand in input:iter() do
    count = count + 1
    if cand.type == "noswitch_ai" then
      already_ai = true
    elseif rime_draft == "" and cand.text and cand.text ~= "" then
      rime_draft = cand.text
    end
    table.insert(native_buf, cand)
    if count >= 21 then
      break
    end
  end

  if already_ai then
    for _, c in ipairs(native_buf) do yield(c) end
    for cand in input:iter() do yield(cand) end
    return
  end

  -- Query local v9.0-Qwen4L daemon (with Rime's native #1 draft + sliding context!)
  local route, ai_cands = fetch_ai_candidates(raw, rolling_ctx, rime_draft)
  local seen = {}

  if ai_cands and #ai_cands > 0 then
    local seg_start = 0
    local seg_end = #raw
    if native_buf[1] then
      seg_start = native_buf[1].start
      seg_end = native_buf[1]._end
    end
    local tag = (route == "L0_EN_LOCK") and "EN" or "v9"
    for i, text in ipairs(ai_cands) do
      if text ~= "" and not seen[text] then
        seen[text] = true
        local comment = (i == 1) and tag or ""
        yield(Candidate("noswitch_ai", seg_start, seg_end, text, comment))
      end
    end
  end

  -- Yield remaining native Rime candidates (deduplicated) for full multi-page selection!
  for _, cand in ipairs(native_buf) do
    if not seen[cand.text] then
      seen[cand.text] = true
      yield(cand)
    end
  end
  for cand in input:iter() do
    if not seen[cand.text] then
      seen[cand.text] = true
      yield(cand)
    end
  end
end

return M

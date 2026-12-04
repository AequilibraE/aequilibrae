-- Shortcodes: icon, badge, mode, button, legend
local icon = dofile(quarto.utils.resolve_path("icon.lua"))

local function text(value)
  if value == nil then return nil end
  local s = pandoc.utils.stringify(value)
  if s ~= "" then return s end
end

local function attr(classes)
  return pandoc.Attr("", classes)
end

local function svg(name, label, size)
  return pandoc.RawInline("html", icon.svg(name, label, size))
end

local mode_icons = { freight = "truck" }

local scales = {
  flow = { "flow-1", "flow-2", "flow-3", "flow-4", "flow-5" },
  vc = { "vc-low", "vc-mid", "vc-high" },
  diff = { "diff-1", "diff-2", "diff-3", "diff-4", "diff-5" },
  cat = { "cat-1", "cat-2", "cat-3", "cat-4", "cat-5", "cat-6", "cat-7", "cat-8" },
}

local function split(list)
  local items = {}
  for item in list:gmatch("[^,]+") do
    table.insert(items, (item:gsub("^%s+", ""):gsub("%s+$", "")))
  end
  return items
end

return {
  icon = function(args, kwargs)
    return svg(text(args[1]), text(kwargs.label), text(kwargs.size))
  end,

  badge = function(args, kwargs)
    local classes = { "ae-badge" }
    local kind = text(kwargs.kind)
    if kind then table.insert(classes, "ae-badge--" .. kind) end
    return pandoc.Span(text(args[1]), attr(classes))
  end,

  mode = function(args, kwargs)
    local name = text(args[1])
    local classes = { "ae-mode" }
    if text(kwargs.active) == "true" then table.insert(classes, "ae-mode--active") end
    local label = text(kwargs.label) or name:sub(1, 1):upper() .. name:sub(2)
    return pandoc.Span({ svg(mode_icons[name] or name), pandoc.Str(label) }, attr(classes))
  end,

  button = function(args, kwargs)
    local classes = { "ae-btn", "ae-btn--" .. (text(kwargs.kind) or "primary") }
    if text(kwargs.size) == "sm" then table.insert(classes, "ae-btn--sm") end
    local content = {}
    local icon_name = text(kwargs.icon)
    if icon_name then table.insert(content, svg(icon_name)) end
    table.insert(content, pandoc.Str(text(args[1])))
    return pandoc.Link(content, text(kwargs.href) or "#", "", attr(classes))
  end,

  legend = function(args, kwargs)
    local scale = text(args[1])
    local ramp = {}
    for _, token in ipairs(scales[scale]) do
      table.insert(ramp, pandoc.Span({}, pandoc.Attr("", {}, { style = "background: var(--" .. token .. ")" })))
    end
    local blocks = {}
    local title = text(kwargs.title)
    if title then
      table.insert(blocks, pandoc.Div(pandoc.Plain(pandoc.Str(title)), attr({ "ae-legend__title" })))
    end
    table.insert(blocks, pandoc.Div(pandoc.Plain(ramp), attr({ "ae-legend__ramp" })))
    local ticks = text(kwargs.ticks) or (scale == "vc" and "0,0.7,1.0,>1")
    if ticks then
      local labels = {}
      for _, tick in ipairs(split(ticks)) do
        table.insert(labels, pandoc.Span(pandoc.Str(tick)))
      end
      table.insert(blocks, pandoc.Div(pandoc.Plain(labels), attr({ "ae-legend__ticks" })))
    end
    return pandoc.Div(blocks, attr({ "ae-legend", "ae-legend--" .. scale }))
  end,
}

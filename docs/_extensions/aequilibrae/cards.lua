-- Div syntax for cards: .ae-cards holds .ae-card divs (attributes: icon, eyebrow, title, href)
local icon = dofile(quarto.utils.resolve_path("icon.lua"))

local function part(class, inline)
  return pandoc.Div(pandoc.Plain(inline), pandoc.Attr("", { class }))
end

local function card(div)
  local a = div.attributes
  local blocks = {}
  if a.icon then
    table.insert(blocks, part("ae-card__icon", pandoc.RawInline("html", icon.svg(a.icon))))
  end
  if a.eyebrow then
    table.insert(blocks, part("ae-card__eyebrow", pandoc.Str(a.eyebrow)))
  end
  if a.title then
    local title = pandoc.Str(a.title)
    if a.href then title = pandoc.Link(title, a.href) end
    table.insert(blocks, part("ae-card__title", title))
  end
  table.insert(blocks, pandoc.Div(div.content, pandoc.Attr("", { "ae-card__body" })))
  if a.href then
    table.insert(blocks, part("ae-card__more", pandoc.Str("Read more \u{2192}")))
    div.classes:insert("ae-card--link")
  end
  div.attributes = {}
  div.content = blocks
  return div
end

function Div(div)
  if div.classes:includes("ae-card") then
    return card(div)
  elseif div.classes:includes("ae-cards") and div.attributes.cols then
    div.classes:insert("ae-cards--" .. div.attributes.cols)
    div.attributes.cols = nil
    return div
  end
end

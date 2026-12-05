-- Div syntax for related links: ::: {.ae-related title="In practice"} holding a bullet list of links
function Div(div)
  if not div.classes:includes("ae-related") then return end
  local title = div.attributes.title
  div.attributes = {}
  if title then
    table.insert(div.content, 1, pandoc.Div(pandoc.Plain(pandoc.Str(title)), pandoc.Attr("", { "ae-related__title" })))
  end
  return div
end

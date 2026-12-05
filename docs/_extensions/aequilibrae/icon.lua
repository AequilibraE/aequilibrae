-- Reads a brand icon from assets/icons and returns an inline <svg> drawn in currentColor.
local M = {}

function M.svg(name, label, size)
  local path = quarto.project.directory .. "/assets/icons/" .. name .. ".svg"
  local file = assert(io.open(path, "r"), "ae: no icon named '" .. name .. "'")
  local source = file:read("*a")
  file:close()

  local drawing = source:match("^<svg[^>]*>(.-)<metadata")
  drawing = drawing:gsub("#16191D", "currentColor")

  local a11y = label and ('role="img" aria-label="' .. label .. '"') or 'aria-hidden="true" focusable="false"'
  local style = ""
  if size then
    if tonumber(size) then size = size .. "px" end
    style = ' style="width:' .. size .. ';height:' .. size .. '"'
  end
  return '<svg class="ae-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75"'
    .. ' stroke-linecap="round" stroke-linejoin="round" ' .. a11y .. style .. '>' .. drawing .. '</svg>'
end

return M

-- Lookups in the .aux label table.
local S = require("state")
local M = {}

-- (a label that only cleveref can resolve, `only`, has no number of its own: \ref prints ?? for it)
function M.label_number(id)
  local l = id and S.labels[id]
  if l and not l.only then return l.num end
  return nil
end

-- The number of the equation a \label sits in, or nil when the .aux says the label points at something else
-- (`tag = false`): in an unnumbered equation* it takes the number of the section or theorem around it.
function M.equation_number(id)
  local l = id and S.labels[id]
  if l and not l.only and l.tag ~= false then return l.num end
  return nil
end

-- A \label written before \caption points at the enclosing section: only accept labels of `kind`.
function M.float_number(id, kind)
  local l = id and S.labels[id]
  if l and l.type == kind then return l.num end
  return nil
end

return M

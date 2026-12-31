{smcl}
{title:Programming helpers for ado files}

{pstd}These commands support common tasks in user-written estimation programs.
The following forms are available.{p_end}

{title:Arguments and options}

{pstd}{cmd:c_local} {it:name text} sets a local macro in the calling scope.
{cmd:_parse comma} {it:left right} {cmd::} {it:source} splits the named local at
a top-level comma. {cmd:_on_colon_parse} {it:before: after} stores the two parts
in {cmd:s(before)} and {cmd:s(after)}.{p_end}

{pstd}{cmd:_get_diopts} {it:display} [{it:rest}]{cmd:,} {it:options} separates
table options from other options. {cmd:opts_exclusive} {cmd:"}{it:list}{cmd:"}
checks that at most one option is present. {cmd:_assert} {it:expression}
[{cmd:, msg(}{it:text}{cmd:) rc(}{it:code}{cmd:)}] checks a scalar expression.
{cmd:_getfilename} {it:path} returns the last component in {cmd:r(filename)}.{p_end}

{title:Variables and results}

{pstd}{cmd:_ms_parse_parts} {it:term} identifies a variable or a single factor level.
{cmd:unopvarlist} {it:varlist} returns underlying variable names in {cmd:r(varlist)}.
{cmd:_ms_findomitted} {it:b V} marks omitted coefficients with zero estimates and variances.
{cmd:mat_capp} {it:C} {cmd::} {it:A B} [{cmd:, miss(}{it:value}{cmd:) cons}]
appends columns by equation and row name.{p_end}

{pstd}{cmd:est_expand} {it:patterns} returns stored estimation names in {cmd:r(names)}.
{cmd:_est hold} {it:name} [{cmd:, restore nullok}] temporarily saves estimates.
{cmd:_est unhold} {it:name} restores them. {cmd:_coef_table} [{cmd:, level(}{it:#}{cmd:)}]
displays posted coefficients and standard errors.{p_end}

{pstd}See also {help program}, {help syntax}, {help matrix} and {help mata}.{p_end}

import re


_STRING_LITERAL_RE = re.compile(
    r'"""(?:\\.|(?!""").)*"""'
    r"|'''(?:\\.|(?!''').)*'''"
    r'|`(?:\\.|[^`\\])*`|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
    re.DOTALL,
)
_NUMBER_LITERAL_RE = re.compile(r"\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|<STR>|<NUM>|[^\w\s]")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_IMPORT_BLOCK_START_RE = re.compile(r"^\s*import\s*\(\s*$")
_PARENTHESIZED_FROM_IMPORT_RE = re.compile(r"^\s*from\s+\S+\s+import\s*\(")
_IMPORT_LIKE_RE = re.compile(
    r"""
    ^\s*(?:
        import\s+.+ |
        from\s+\S+\s+import\s+.+ |
        pragma\s+.+ |
        package\s+\S+.* |
        \#\s*include\s+.+ |
        \#\s*import\s+.+ |
        (?:global\s+)?using\s+(?:namespace\s+)?(?:static\s+)?[\w.]+(?:\s*=\s*[\w.]+)?\s*;? |
        library\s*\(.+\)\s*;? |
        source\s*\(.+\)\s*;? |
        use\s+[\w\\:,*{}\s]+;? |
        local\s+\w+\s*=\s*require\s*\(.+\)\s*;? |
        extern\s+crate\s+\S+.* |
        require(?:_once|_relative)?\s*(?:\(?\s*.+) |
        include(?:_once)?\s*(?:\(?\s*.+) |
        (?:const|let|var)\s+.+?=\s*require\s*\(.+\)\s*;?
    )\s*$
    """,
    re.VERBOSE,
)
_HASH_DIRECTIVES = (
    "#include",
    "#import",
    "#define",
    "#if",
    "#ifdef",
    "#ifndef",
    "#elif",
    "#else",
    "#endif",
    "#pragma",
    "#undef",
    "#line",
    "#error",
    "#warning",
    "#region",
    "#endregion",
    "#nullable",
)
_KEYWORDS = {
    "__halt_compiler",
    "abstract",
    "any",
    "and",
    "as",
    "asserts",
    "async",
    "auto",
    "await",
    "base",
    "bigint",
    "begin",
    "boolean",
    "bool",
    "break",
    "case",
    "catch",
    "chan",
    "char",
    "class",
    "clone",
    "const",
    "constructor",
    "continue",
    "contract",
    "crate",
    "crossinline",
    "data",
    "debugger",
    "defer",
    "def",
    "default",
    "deferred",
    "delegate",
    "delete",
    "declare",
    "deinit",
    "do",
    "double",
    "dynamic",
    "echo",
    "elsif",
    "elif",
    "else",
    "elseif",
    "end",
    "ensure",
    "enum",
    "event",
    "except",
    "export",
    "extends",
    "extension",
    "extern",
    "external",
    "fallthrough",
    "factory",
    "false",
    "field",
    "file",
    "final",
    "finally",
    "float",
    "fn",
    "for",
    "foreach",
    "forsome",
    "from",
    "func",
    "function",
    "fun",
    "get",
    "global",
    "go",
    "goto",
    "guard",
    "hide",
    "if",
    "immutable",
    "impl",
    "implicit",
    "import",
    "in",
    "include",
    "include_once",
    "infer",
    "instanceof",
    "interface",
    "int",
    "internal",
    "indexed",
    "indirect",
    "infix",
    "init",
    "inout",
    "is",
    "isset",
    "keyof",
    "late",
    "lateinit",
    "lambda",
    "lazy",
    "let",
    "library",
    "lock",
    "long",
    "loop",
    "macro_rules",
    "map",
    "match",
    "memory",
    "mixin",
    "mod",
    "modifier",
    "module",
    "mut",
    "namespace",
    "never",
    "new",
    "nameof",
    "next",
    "nil",
    "noinline",
    "none",
    "not",
    "number",
    "null",
    "object",
    "on",
    "open",
    "operator",
    "or",
    "out",
    "override",
    "package",
    "pass",
    "part",
    "payable",
    "private",
    "pragma",
    "precedencegroup",
    "protected",
    "public",
    "pub",
    "raise",
    "range",
    "readonly",
    "redo",
    "ref",
    "reified",
    "repeat",
    "required",
    "require",
    "require_once",
    "require_relative",
    "rethrow",
    "rethrows",
    "return",
    "returns",
    "revert",
    "rescue",
    "retry",
    "sealed",
    "self",
    "set",
    "show",
    "select",
    "short",
    "signed",
    "some",
    "static",
    "storage",
    "string",
    "struct",
    "subscript",
    "super",
    "suspend",
    "switch",
    "sync",
    "tailrec",
    "this",
    "throw",
    "throws",
    "trait",
    "true",
    "try",
    "type",
    "typealias",
    "typedef",
    "uint",
    "uint256",
    "template",
    "then",
    "typename",
    "unless",
    "unknown",
    "undefined",
    "use",
    "using",
    "val",
    "unsafe",
    "until",
    "var",
    "virtual",
    "void",
    "volatile",
    "when",
    "where",
    "while",
    "willset",
    "with",
    "yield",
    "view",
    "weak",
    "symbol",
    "satisfies",
    "unique",
}


_SUPPORTED_PREPROCESS_LANGUAGES = (
    "java",
    "python",
    "c",
    "cpp",
    "go",
    "javascript",
    "typescript",
    "kotlin",
    "scala",
    "swift",
    "solidity",
    "dart",
    "php",
    "ruby",
    "rust",
    "csharp",
    "lua",
    "julia",
    "r",
    "objc",
)
_PREPROCESS_LANGUAGE_ALIASES = {
    "c++": "cpp",
    "c#": "csharp",
    "cs": "csharp",
    "js": "javascript",
    "objective-c": "objc",
    "objectivec": "objc",
    "py": "python",
    "ts": "typescript",
}
_SLASH_LINE_COMMENT_LANGUAGES = {
    "c",
    "cpp",
    "csharp",
    "dart",
    "go",
    "java",
    "javascript",
    "kotlin",
    "objc",
    "php",
    "rust",
    "scala",
    "solidity",
    "swift",
    "typescript",
}
_LUA_LINE_COMMENT_LANGUAGES = {"lua"}
_HASH_LINE_COMMENT_LANGUAGES = {"julia", "php", "python", "r", "ruby"}
_SLASH_BLOCK_COMMENT_LANGUAGES = _SLASH_LINE_COMMENT_LANGUAGES
_LUA_BLOCK_COMMENT_LANGUAGES = {"lua"}
_GENERIC_LINE_COMMENT_MARKERS = ("//", "#")
_GENERIC_BLOCK_COMMENT_MARKERS = (("/*", "*/"), ("--[[", "]]"))


def available_preprocess_modes():
    return ("none", "normalize", "basic", "advanced", "raw", "trimmed")


def available_preprocess_languages():
    return _SUPPORTED_PREPROCESS_LANGUAGES


def normalize_preprocess_language(language):
    key = (language or "").strip().lower().replace("_", "-")
    return _PREPROCESS_LANGUAGE_ALIASES.get(key, key)


def normalize_newlines(text):
    return (text or "").replace("\r\n", "\n").replace("\r", "\n")


def trim_trailing_whitespace(text):
    lines = [line.rstrip() for line in normalize_newlines(text).split("\n")]
    return "\n".join(lines)


def drop_blank_lines(text):
    lines = [line for line in normalize_newlines(text).split("\n") if line.strip()]
    return "\n".join(lines)


def _block_comment_markers(language=None):
    normalized_language = normalize_preprocess_language(language)
    if not normalized_language:
        return _GENERIC_BLOCK_COMMENT_MARKERS

    markers = []
    if normalized_language in _SLASH_BLOCK_COMMENT_LANGUAGES:
        markers.append(("/*", "*/"))
    if normalized_language in _LUA_BLOCK_COMMENT_LANGUAGES:
        markers.append(("--[[", "]]"))
    if normalized_language not in _SUPPORTED_PREPROCESS_LANGUAGES:
        markers.extend(_GENERIC_BLOCK_COMMENT_MARKERS)
    return tuple(markers)


def _line_comment_markers(language=None):
    normalized_language = normalize_preprocess_language(language)
    if not normalized_language:
        return _GENERIC_LINE_COMMENT_MARKERS

    markers = []
    if normalized_language in _HASH_LINE_COMMENT_LANGUAGES:
        markers.append("#")
    if normalized_language in _SLASH_LINE_COMMENT_LANGUAGES:
        markers.append("//")
    if normalized_language in _LUA_LINE_COMMENT_LANGUAGES:
        markers.append("--")
    if normalized_language not in _SUPPORTED_PREPROCESS_LANGUAGES:
        for marker in _GENERIC_LINE_COMMENT_MARKERS:
            if marker not in markers:
                markers.append(marker)
    return tuple(markers)


def _strip_block_comments_with_markers(text, markers, language=None):
    value = normalize_newlines(text)
    if not markers:
        return value

    line_markers = _line_comment_markers(language)
    normalized_language = normalize_preprocess_language(language)

    cleaned = []
    index = 0
    quote = None
    escaped = False
    block_end = None

    while index < len(value):
        if block_end:
            if value.startswith(block_end, index):
                cleaned.append(" ")
                index += len(block_end)
                block_end = None
                continue
            if value[index] == "\n":
                cleaned.append("\n")
            index += 1
            continue

        char = value[index]
        if quote:
            cleaned.append(char)
            if escaped:
                escaped = False
            elif char == "\\" and quote != "`":
                escaped = True
            elif char == quote:
                quote = None
            index += 1
            continue

        if char in ("'", '"', "`"):
            quote = char
            cleaned.append(char)
            index += 1
            continue

        matched = False
        for start_marker, end_marker in markers:
            if value.startswith(start_marker, index):
                cleaned.append(" ")
                index += len(start_marker)
                block_end = end_marker
                matched = True
                break
        if matched:
            continue

        # Quotes and block delimiters inside line comments are plain comment
        # text. Preserve the line for strip_line_comments(), without allowing
        # it to change the scanner state for the following source lines.
        if any(value.startswith(marker, index) for marker in line_markers):
            line_start = value.rfind("\n", 0, index) + 1
            is_hash_directive = (
                char == "#"
                and not normalized_language
                and not value[line_start:index].strip()
                and value.startswith(_HASH_DIRECTIVES, index)
            )
            if not is_hash_directive:
                line_end = value.find("\n", index)
                if line_end < 0:
                    cleaned.append(value[index:])
                    break
                cleaned.append(value[index:line_end])
                index = line_end
                continue

        cleaned.append(char)
        index += 1

    return "".join(cleaned)


def strip_block_comments(text, language=None):
    return _strip_block_comments_with_markers(
        text, _block_comment_markers(language), language=language
    )


def _strip_line_comment_with_markers(line, markers, language=None, triple_quote=None):
    if not markers:
        return line, triple_quote
    normalized_language = normalize_preprocess_language(language)
    if "#" in markers and not normalized_language and line.lstrip().startswith(_HASH_DIRECTIVES):
        return line, triple_quote

    index = 0
    quote = None
    escaped = False
    supports_triple_quotes = normalized_language == "python"

    while index < len(line):
        if triple_quote:
            if line.startswith(triple_quote, index) and not escaped:
                index += len(triple_quote)
                triple_quote = None
                continue
            if escaped:
                escaped = False
            elif line[index] == "\\":
                escaped = True
            index += 1
            continue

        char = line[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\" and quote != "`":
                escaped = True
            elif char == quote:
                quote = None
            index += 1
            continue

        if supports_triple_quotes and line.startswith(("'''", '\"\"\"'), index):
            triple_quote = line[index : index + 3]
            escaped = False
            index += 3
            continue

        if char in ("'", '"', "`"):
            quote = char
            index += 1
            continue

        for marker in markers:
            if line.startswith(marker, index):
                return line[:index].rstrip(), triple_quote
        index += 1

    return line, triple_quote


def strip_line_comments(text, language=None):
    markers = _line_comment_markers(language)
    cleaned_lines = []
    triple_quote = None
    for line in normalize_newlines(text).split("\n"):
        cleaned, triple_quote = _strip_line_comment_with_markers(
            line,
            markers,
            language=language,
            triple_quote=triple_quote,
        )
        cleaned_lines.append(cleaned.rstrip())
    return "\n".join(cleaned_lines)


def strip_import_like_lines(text):
    cleaned_lines = []
    in_import_block = False
    import_parenthesis_depth = 0
    for line in normalize_newlines(text).split("\n"):
        if in_import_block:
            import_parenthesis_depth += line.count("(") - line.count(")")
            if import_parenthesis_depth <= 0:
                in_import_block = False
            continue
        if _IMPORT_BLOCK_START_RE.match(line):
            in_import_block = True
            import_parenthesis_depth = 1
            continue
        if _PARENTHESIZED_FROM_IMPORT_RE.match(line):
            import_parenthesis_depth = line.count("(") - line.count(")")
            in_import_block = import_parenthesis_depth > 0
            continue
        if _IMPORT_LIKE_RE.match(line):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def collapse_whitespace(text):
    parts = [piece for piece in re.split(r"\s+", text or "") if piece]
    return " ".join(parts)


def normalize_literal_placeholders(text):
    value = _STRING_LITERAL_RE.sub(" <STR> ", text or "")
    return _NUMBER_LITERAL_RE.sub(" <NUM> ", value)


def canonicalize_identifiers(text):
    mapping = {}
    next_index = 1
    normalized = []
    for token in _TOKEN_RE.findall(text or ""):
        if token in ("<STR>", "<NUM>"):
            normalized.append(token)
            continue
        if _IDENTIFIER_RE.match(token):
            lowered = token.lower()
            if lowered in _KEYWORDS:
                normalized.append(lowered)
                continue
            if token not in mapping:
                mapping[token] = f"id{next_index}"
                next_index += 1
            normalized.append(mapping[token])
            continue
        normalized.append(token)
    return " ".join(normalized)


def preprocess_code(text, mode="none", language=None):
    """Normalize CRLF/CR to LF. Raw retains all other whitespace, none keeps legacy trimming."""
    selected_mode = (mode or "none").strip().lower()
    if selected_mode == "raw":
        return normalize_newlines(text)

    value = trim_trailing_whitespace(text)

    if selected_mode in {"none", "trimmed"}:
        return value.strip()

    if selected_mode == "normalize":
        return drop_blank_lines(value).strip()

    if selected_mode == "basic":
        value = strip_block_comments(value, language=language)
        value = strip_line_comments(value, language=language)
        value = drop_blank_lines(value)
        return collapse_whitespace(value)

    if selected_mode == "advanced":
        value = strip_block_comments(value, language=language)
        value = strip_line_comments(value, language=language)
        value = strip_import_like_lines(value)
        value = drop_blank_lines(value)
        value = normalize_literal_placeholders(value)
        value = canonicalize_identifiers(value)
        return collapse_whitespace(value)

    raise ValueError(f"Unsupported preprocess mode: {mode}")

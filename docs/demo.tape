# Terminal demo for the README and posts, recorded with VHS
# (https://github.com/charmbracelet/vhs):
#
#     vhs docs/demo.tape
#
# Run it from the project root with a configured PaperPulse (paperpulse.toml,
# .env) and a reachable LLM. Run `uv run paperpulse run --no-record` once
# beforehand so new papers are fetched and embeddings and assessments are
# cached; the recording then shows the whole pipeline in seconds. The demo
# itself saves no digest (--no-record).

Output docs/img/demo.gif
Output docs/img/demo.mp4

Set Shell "bash"
Set FontSize 17
Set Width 1600
Set Height 1000
Set Padding 28
Set TypingSpeed 45ms
Set Theme { "name": "paperpulse", "background": "#0e1117", "foreground": "#e6edf3", "cursor": "#0aac23", "selection": "#232a33", "black": "#0e1117", "red": "#eb6263", "green": "#0aac23", "yellow": "#d28e05", "blue": "#338ced", "magenta": "#e24d8b", "cyan": "#00a888", "white": "#e6edf3", "brightBlack": "#6b7280", "brightRed": "#eb6263", "brightGreen": "#0aac23", "brightYellow": "#d28e05", "brightBlue": "#338ced", "brightMagenta": "#e24d8b", "brightCyan": "#00a888", "brightWhite": "#ffffff" }

# A neutral prompt and a short command, set up off camera.
Hide
Type "export PS1='$ ' && alias paperpulse='uv run --quiet paperpulse' && clear"
Enter
Show

# 1. Fetch new papers, then rank them: filters, hybrid retrieval, LLM assessment.
Type "paperpulse run --no-record -o /tmp/paperpulse-demo.json"
Sleep 400ms
Enter
Sleep 9s

# 2. The digest as a reading list: why each paper, and where to read it.
Type "clear && paperpulse read /tmp/paperpulse-demo.json --top-only"
Sleep 300ms
Enter
Sleep 9s

# tmux Quick Start Tutorial

**tmux** (Terminal Multiplexer) lets you switch easily between several programs in one terminal, detach them (they keep running in the background), and reattach them to a different terminal.

---

## Core Concepts

* **Session:** A single collection of pseudo-terminals under the management of tmux. You can have multiple sessions running in the background.
* **Window:** Equivalent to a tab in a web browser. Each session can have multiple windows.
* **Pane:** A split within a window. You can divide a single window into multiple horizontal and vertical panes.
* **Prefix Key:** By default, tmux commands are triggered by pressing a prefix key combination first, releasing it, and then pressing a command key. 
  * **Default Prefix:** `Ctrl + b` (often written as `C-b`).

---

## 12 Common Tasks & Examples

### 1. Start a New Named Session
Instead of just typing `tmux` (which names your session `0`), give it a descriptive name so you can find it later.
```bash
tmux new -s web-dev
```

### 2. Detach from a Session (Leave it Running)
When you want to exit your terminal or do something else while keeping your processes running in the background:
* **Inside tmux:** Press `Ctrl + b`, release, then press `d`.
* **Via command line:**
```bash
tmux detach
```

### 3. List Active Sessions
See all the tmux sessions currently running in the background.
```bash
tmux ls
```

### 4. Reattach to an Existing Session
Jump back into a session you previously detached from.
```bash
# Attach to the last used session
tmux attach

# Attach to a specific named session
tmux attach -t web-dev
```

### 5. Kill (Close) a Session
Terminate a session and all programs running inside it.
* **From outside tmux:**
```bash
tmux kill-session -t web-dev
```
* **From inside tmux:** Type `exit` in all panes, or press `Ctrl + b`, type `:kill-session`, and press `Enter`.

### 6. Split a Window Vertically (Side-by-Side)
Divide your current view into left and right panes.
* **Shortcut:** `Ctrl + b` then `%`

### 7. Split a Window Horizontally (Top-and-Bottom)
Divide your current view into top and bottom panes.
* **Shortcut:** `Ctrl + b` then `"`

### 8. Navigate Between Panes
Move your cursor focus from one split pane to another.
* **Shortcut:** `Ctrl + b` then `Arrow Key` (`Up`, `Down`, `Left`, or `Right`)
* *Tip:* Press `Ctrl + b` then `o` to cycle through panes in order.

### 9. Zoom (Maximize) a Pane Temporarily
Need to read a long log file in a tiny pane? Toggle full-screen mode for just that pane, then toggle it back when you're done.
* **Shortcut:** `Ctrl + b` then `z`

### 10. Create and Navigate Windows (Tabs)
Manage multiple full-screen workspaces within the same session.
* **Create a new window:** `Ctrl + b` then `c`
* **Next window:** `Ctrl + b` then `n`
* **Previous window:** `Ctrl + b` then `p`
* **Jump to specific window by number:** `Ctrl + b` then `0` (or `1`, `2`, etc.)

### 11. Rename the Current Window
Keep your bottom status bar organized by naming your windows based on what they are doing (e.g., `editor`, `server`, `logs`).
* **Shortcut:** `Ctrl + b` then `,` (comma), type the new name, and press `Enter`.

### 12. Scroll Up and Down (Copy Mode)
Because tmux manages its own terminal buffer, normal mouse-wheel scrolling or `Shift + PageUp` won't work by default. You must enter **Copy Mode** to scroll.
1. **Enter Copy Mode:** `Ctrl + b` then `[`
2. **Scroll:** Use `Arrow Keys`, `Page Up`, or `Page Down` to read output history.
3. **Exit Copy Mode:** Press `q` (or `Esc`).

---

## Bonus: Essential `~/.tmux.conf` Tweaks
Create a file at `~/.tmux.conf` and add these lines to make tmux much more user-friendly out of the box:

```tmux
# Enable mouse support (click panes, resize borders, scroll with wheel)
set -g mouse on

# Start window and pane numbering at 1 instead of 0
set -g base-index 1
setw -g pane-base-index 1

# Intuitive split commands (| and -)
bind | split-window -h
bind - split-window -v
```
*(After saving, reload the config inside tmux by pressing `Ctrl + b`, typing `:source-file ~/.tmux.conf`, and hitting `Enter`.)*

** Generated entirely with Gemini using this prompt:
> Can you create a quick start tutorial for tmux in markdown?  Maybe a dozen examples of how to do common tasks.


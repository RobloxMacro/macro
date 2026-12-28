"""Double-click this to open the macro. The same as "py gui.py", without the black window."""
from pathlib import Path

if (Path(__file__).resolve().parent / "gui.py").is_file():
    import gui
    gui.main()
else:
    import tkinter as tk
    from tkinter import messagebox
    tk.Tk().withdraw()
    messagebox.showerror("AOTR Macro", "gui.py is not next to this file.\n\nUnpack the whole ZIP into a folder and open AOTR Macro.pyw "
                                       "there. For the desktop, make a shortcut instead of moving the file.")

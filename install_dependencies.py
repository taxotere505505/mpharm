"""Optional one-time dependency installer; double click."""
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
root=tk.Tk(); root.title('Install dependencies'); root.geometry('460x120')
tk.Label(root,text='Installing required packages. Please wait...\nInternet access is required. A message will appear when complete.').pack(pady=25)
root.update()
def install():
    base=Path(__file__).resolve().parent
    try:
        result=subprocess.run([sys.executable,'-m','pip','install','-r',str(base/'requirements.txt')],capture_output=True,text=True,encoding='utf-8',errors='replace')
        (base/'installation_log.txt').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        if result.returncode: raise RuntimeError('Installation failed. See installation_log.txt.')
        messagebox.showinfo('Complete','Installation complete. You can now double-click run_analysis.py.')
    except Exception as e: messagebox.showerror('Installation error',str(e))
    finally: root.destroy()
root.after(100,install); root.mainloop()

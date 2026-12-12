"""Double-click this file to analyse XML files next to it. No terminal needed."""
import sys
import traceback
from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import messagebox
import contextlib
import os


def run():
    base=Path(__file__).resolve().parent
    root=tk.Tk()
    root.title('TrackMate movement analysis')
    root.geometry('650x210')
    tk.Label(root,text='Analysing XML files in this folder...',font=('Arial',13)).pack(pady=18)
    tk.Label(root,text='6 fps | 0.153308 mm/pixel | Inactivity threshold 1 mm/s\nThree recordings are averaged per vial. Please keep this window open.',wraplength=620).pack(pady=5)
    root.update()
    def work():
        output=base/('results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        try:
            output.mkdir()
            with (output/'run_log.txt').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                import analyse_movement
                args=[str(base),'--output',str(output),'--fps','6','--override-unit-labels','--require-design']
                if (base/'manifest.csv').is_file(): args+=['--manifest',str(base/'manifest.csv')]
                analyse_movement.main(args)
            messagebox.showinfo('Analysis complete',f'Analysis completed.\nResults saved to:\n{output}\n\nCheck file_mapping.csv to confirm which recordings belong to each vial.',parent=root)
            if hasattr(os,'startfile'): os.startfile(str(output))
        except BaseException:
            error=traceback.format_exc()
            output.mkdir(exist_ok=True)
            (output/'error_log.txt').write_text(error,encoding='utf-8')
            detail=error.strip().splitlines()[-1]
            if 'ModuleNotFoundError' in error:
                detail+='\nMissing dependency: double-click install_dependencies.py, then try again.'
            messagebox.showerror('Analysis failed',detail+'\n\nFull error saved to:\n'+str(output/'error_log.txt'),parent=root)
        finally:
            root.destroy()
    root.after(150,work)
    root.mainloop()

if __name__=='__main__': run()

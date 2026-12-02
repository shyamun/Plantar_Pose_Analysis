' Starts Plantar Pose Analysis without a console window. Used by the Desktop shortcut.
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
here = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = here
sh.Run "pythonw.exe """ & here & "\PlantarPoseAnalysis.pyw""", 1, False

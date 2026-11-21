"""
Installs all 3 compiled Vietnamese Handwriting .ttf fonts into the current Windows user's
local font directory + HKCU Registry + broadcasts WM_FONTCHANGE (no Admin rights required).
"""

import ctypes
import os
import shutil
import winreg

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
FONTS = [
    ("VietTayMau-Dep.ttf", "Viet Tay Mau - Dep (TrueType)"),
    ("VietTayMau-TrungBinh.ttf", "Viet Tay Mau - Trung Binh (TrueType)"),
    ("VietTayMau-Xau.ttf", "Viet Tay Mau - Xau (TrueType)"),
]


def main():
    local_app = os.environ.get("LOCALAPPDATA", os.path.expanduser(r"~\AppData\Local"))
    dest_dir = os.path.join(local_app, "Microsoft", "Windows", "Fonts")
    os.makedirs(dest_dir, exist_ok=True)

    reg_path = r"Software\Microsoft\Windows NT\CurrentVersion\Fonts"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_path, 0, winreg.KEY_SET_VALUE) as key:
        for fname, reg_name in FONTS:
            src = os.path.join(PROJ, "fonts", fname)
            dst = os.path.join(dest_dir, fname)
            if os.path.exists(dst):
                ctypes.windll.gdi32.RemoveFontResourceW(dst)
            try:
                shutil.copy2(src, dst)
            except PermissionError:
                base, ext = os.path.splitext(fname)
                dst = os.path.join(dest_dir, f"{base}_v2{ext}")
                shutil.copy2(src, dst)
            winreg.SetValueEx(key, reg_name, 0, winreg.REG_SZ, dst)
            ctypes.windll.gdi32.AddFontResourceW(dst)
            print(f"[OK] Installed: {reg_name} -> {dst}")

    # Broadcast WM_FONTCHANGE (0x001D) with 1000ms timeout so it never hangs
    HWND_BROADCAST = 0xFFFF
    WM_FONTCHANGE = 0x001D
    SMTO_ABORTIFHUNG = 0x0002
    res = ctypes.c_ulong()
    ctypes.windll.user32.SendMessageTimeoutW(
        HWND_BROADCAST, WM_FONTCHANGE, 0, 0, SMTO_ABORTIFHUNG, 1000, ctypes.byref(res)
    )
    print("All 3 fonts registered and active in Windows!")


if __name__ == "__main__":
    main()

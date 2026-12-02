ramyainfer - chat with an AI that runs on your own computer
=============================================================

Nothing is sent to the internet while you chat. You need the internet only once, to download a model.


WINDOWS - the easy way
----------------------
1. Double-click  ramyainfer.exe
   (If Windows says "Windows protected your PC": click "More info", then "Run anyway".
    This appears because the program is new and not signed, not because something is wrong.)
2. It asks to download a model. Type  y  and press Enter. Wait until the download finishes.
3. Type a message and press Enter. That's it!

To close it: type  /exit  and press Enter, or just close the window.


CHAT IN YOUR WEB BROWSER (Windows)
----------------------------------
1. Open this folder. Click the address bar at the top of the window, type  cmd  and press Enter.
   A black window opens.
2. Type:   ramyainfer web
   and press Enter. Your browser opens the chat page.
3. Keep the black window open while you chat. Close it when you are done.


LINUX
-----
In a terminal, inside this folder:
    ./ramyainfer pull qwen3-0.6b      (download a small model, once)
    ./ramyainfer chat                 (chat in the terminal)
    ./ramyainfer web                  (chat in the browser)


MORE
----
    ramyainfer pull              list all models and which ones fit your computer
    ramyainfer pull qwen3.5-4b   a smarter model (2.7 GB, good for computers with 8 GB of memory)
    ramyainfer chat --think low  let the model think before it answers
    ramyainfer serve             a server other apps can use (OpenAI-compatible, http://127.0.0.1:8080/v1)

Full guide: https://github.com/suyashkrishangarg/ramyainference/blob/main/GUIDE.md

Needs: a 64-bit Intel or AMD processor from 2013 or later (AVX2), Windows 10/11 or Linux, and at least 4 GB of memory.

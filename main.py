import time
import threading
from pynput.mouse import Button, Controller
from pynput.keyboard import Listener, Key

mouse = Controller()
clicking = False
running = True

CLICK_INTERVAL = 0.01  # seconds (0.1 = 10 clicks per second)

def clicker():
    while running:
        if clicking:
            mouse.click(Button.left)
            time.sleep(CLICK_INTERVAL)
        else:
            time.sleep(0.1)
def on_press(key):
    global clicking, running

    if key == Key.q:
        clicking = not clicking
        print("Clicking:", clicking)

    if key == Key.esc:
        running = False
        print("Exiting...")
        return False  # stop listener

# start clicking thread
thread = threading.Thread(target=clicker)
thread.start()

# listen for hotkeys
with Listener(on_press=on_press) as listener:
    listener.join()

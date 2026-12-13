import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))   # repo root, which holds house/
from house import *
ep = Episode(HERE, title_bn='পরীক্ষা', title_en='Test')
@ep.shot('room', set='tin_room', mood='night')
def room(s):
    s.fade_in(0.5); s.amb('room_night')
    lamp = s.prop('lantern', 660, 590, lit=1.0, handle_up=False)
    a = s.actor('thakuma', 550, 555, pose='sit_cross'); s.shadow(a, lamp)
    s.wait(3)
if __name__ == '__main__':
    ep.main()

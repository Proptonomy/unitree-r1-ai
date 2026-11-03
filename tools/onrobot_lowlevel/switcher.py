"""rt/api/motion_switcher: check (1001), select (1002 {"name":..}), release (1003). Usage: switcher.py check|release|select ai"""
import sys, json
from lowlib import Api
a = Api("motion_switcher")
cmd = sys.argv[1]
if cmd == "check": print(a.call(1001))
elif cmd == "release": print(a.call(1003))
elif cmd == "select": print(a.call(1002, json.dumps({"name": sys.argv[2]})))

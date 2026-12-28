import sys

# B1: Arabic words are printed to the console. A Windows console or pipe that uses an old
# code page (cp1252) cannot show them and would crash; replace them with '?' instead.
# (Run with python -X utf8 to see the Arabic letters.)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

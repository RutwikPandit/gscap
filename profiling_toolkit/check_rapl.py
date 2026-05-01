#!/usr/bin/env python3
import os

base = "/sys/class/powercap"
if not os.path.exists(base):
    print("No powercap sysfs!")
else:
    for e in sorted(os.listdir(base)):
        path = os.path.join(base, e)
        name_f = os.path.join(path, "name")
        energy_f = os.path.join(path, "energy_uj")
        if os.path.exists(name_f):
            try:
                name = open(name_f).read().strip()
                uj = open(energy_f).read().strip()
                print(f"{e}: {name} = {uj} uj")
            except PermissionError:
                print(f"{e}: PERMISSION DENIED")
            except Exception as ex:
                print(f"{e}: error {ex}")

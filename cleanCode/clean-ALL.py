import subprocess

# define the execute list
scripts = ["cleanA.py",
           "cleanB.py",
           "cleanC.py",
           "cleanD.py",
           "cleanE.py",
           "cleanF.py"
           ]

# execute each script
for script in scripts:
    print(f"Running {script}...")
    subprocess.run(["python", script])
    print()

print("All scripts executed.")

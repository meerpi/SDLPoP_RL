================================================================================
                    SDLPoP_RL - Prince of Persia RL Environment
                         Setup Guide for Arch Linux
================================================================================

This guide helps you set up and run test_env.py to get the same results.

--------------------------------------------------------------------------------
1. CLONE THE REPOSITORY
--------------------------------------------------------------------------------

git clone https://github.com/meerpi/SDLPoP_RL.git
cd SDLPoP_RL

--------------------------------------------------------------------------------
2. INSTALL SYSTEM DEPENDENCIES
--------------------------------------------------------------------------------

sudo pacman -S base-devel sdl2 sdl2_image python python-pip pkg-config

--------------------------------------------------------------------------------
3. SET UP PYTHON VIRTUAL ENVIRONMENT
--------------------------------------------------------------------------------

python -m venv .venv
source .venv/bin/activate

pip install gymnasium numpy pillow

--------------------------------------------------------------------------------
4. BUILD THE SHARED LIBRARY
--------------------------------------------------------------------------------

cd SDLPoP/src
make clean
make shared
cd ../..

This creates libSDLPoP.so in SDLPoP/src/

--------------------------------------------------------------------------------
5. UPDATE PATHS IN POP_env.py
--------------------------------------------------------------------------------

Edit POP_env.py and update line 14 to point to YOUR SDLPoP directory:

    self.path = "/path/to/your/SDLPoP_RL/SDLPoP"

For example, if you cloned to ~/projects/SDLPoP_RL:
    self.path = "/home/yourusername/projects/SDLPoP_RL/SDLPoP"

Also update line 6 in test_env.py:

    sys.path.insert(0, '/path/to/your/SDLPoP_RL')

--------------------------------------------------------------------------------
6. RUN THE TEST
--------------------------------------------------------------------------------

# Make sure you're in the project root and venv is activated
source .venv/bin/activate
python test_env.py

--------------------------------------------------------------------------------
EXPECTED OUTPUT
--------------------------------------------------------------------------------

You should see output like:

    Creating environment...
    Testing reset...
      Obs pixels shape: (84, 84, 3)
      Obs state: [3. 3. 1. 1.]
      Info: {'hp': 3}

    Testing 100 random steps...
      Step 0: action=X, reward=0.010, hp=3
      Step 20: action=X, reward=X.XXX, hp=3
      ...
      (may see "DIED at step X! Resetting..." if character dies)

    Total reward: X.XX
    Environment test PASSED!

--------------------------------------------------------------------------------
TROUBLESHOOTING
--------------------------------------------------------------------------------

1. "error while loading shared libraries: libSDL2..."
   -> Run: sudo pacman -S sdl2 sdl2_image

2. "ModuleNotFoundError: No module named 'gymnasium'"
   -> Activate venv: source .venv/bin/activate
   -> Install: pip install gymnasium numpy pillow

3. "OSError: ./src/libSDLPoP.so: cannot open shared object file"
   -> Build the library: cd SDLPoP/src && make shared

4. Build errors about missing headers
   -> Install dev packages: sudo pacman -S base-devel

5. "Use of undeclared identifier" errors during build
   -> Make sure you have the latest code from the repository

--------------------------------------------------------------------------------
FILE STRUCTURE
--------------------------------------------------------------------------------

SDLPoP_RL/
├── POP_env.py          # Main RL environment wrapper
├── POP_multienv.py     # Multi-environment wrapper
├── test_env.py         # Basic test script (run this!)
├── test_*.py           # Other test scripts
├── readme.txt          # This file
├── SDLPoP/             # Prince of Persia game
│   ├── src/            # Source code
│   │   ├── libSDLPoP.so    # Shared library (after make shared)
│   │   ├── Makefile
│   │   └── *.c, *.h
│   ├── data/           # Game data files
│   └── prince          # Standalone executable
└── .venv/              # Python virtual environment

================================================================================

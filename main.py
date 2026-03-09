import os
from ai_chatter.app import main


if __name__ == "__main__":
    code = main()
    os._exit(code)

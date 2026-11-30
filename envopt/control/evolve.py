from .loop import main

if __name__ == "__main__":
    import sys
    from .workspace import HERE
    sys.path.insert(0, str(HERE))
    main()

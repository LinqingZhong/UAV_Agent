"""Compatibility entry point for the Go2 fleet monitor."""

from .unitree.watch import Watch, main

__all__ = ['Watch', 'main']


if __name__ == '__main__':
    main()

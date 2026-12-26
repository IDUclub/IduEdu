import warnings
from functools import wraps
from typing import Callable, ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


def renamed_parameters(**old_to_new: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Accept renamed keywords during the transition to their new names."""

    def decorate(function: Callable[_P, _R]) -> Callable[_P, _R]:
        name = function.__name__

        @wraps(function)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            if kwargs:
                for old, new in old_to_new.items():
                    if old not in kwargs:
                        continue
                    if new in kwargs:
                        raise TypeError(f"{name}() received both `{old}` and `{new}`")
                    warnings.warn(
                        f"`{old}` of {name}() is renamed to `{new}`; the old name will be removed in IduEdu 4.0",
                        FutureWarning,
                        stacklevel=2,
                    )
                    kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)

        return wrapped

    return decorate

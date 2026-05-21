import json
from datetime import UTC, datetime, timedelta
from functools import wraps
from typing import Any, ParamSpec, Protocol, TypeVar
from urllib.request import urlopen

INVALID_CRITICAL_COUNT = "Breaker count must be positive integer!"
INVALID_RECOVERY_TIME = "Breaker recovery time must be positive integer!"
VALIDATIONS_FAILED = "Invalid decorator args."
TOO_MUCH = "Too much requests, just wait."


P = ParamSpec("P")
R_co = TypeVar("R_co", covariant=True)


class CallableWithMeta(Protocol[P, R_co]):
    __name__: str
    __module__: str

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R_co: ...


class BreakerError(Exception):
    def __init__(self, func_name: str, block_time: datetime) -> None:
        super().__init__(TOO_MUCH)
        self.func_name = func_name
        self.block_time = block_time


class CircuitBreaker:
    def __init__(
        self,
        critical_count: int = 5,
        time_to_recover: int = 30,
        triggers_on: type[Exception] = Exception,
    ) -> None:
        errors: list[Exception] = []
        if not isinstance(critical_count, int) or isinstance(critical_count, bool) or critical_count <= 0:
            errors.append(ValueError(INVALID_CRITICAL_COUNT))
        if not isinstance(time_to_recover, int) or isinstance(time_to_recover, bool) or time_to_recover <= 0:
            errors.append(ValueError(INVALID_RECOVERY_TIME))
        if errors:
            raise ExceptionGroup(VALIDATIONS_FAILED, errors)
        self._critical_count = critical_count
        self._time_to_recover = time_to_recover
        self._triggers_on = triggers_on

    def __call__(self, func: CallableWithMeta[P, R_co]) -> CallableWithMeta[P, R_co]:
        failure_count = 0
        blocked_at: datetime | None = None
        func_name = f"{func.__module__}.{func.__name__}"

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R_co:
            nonlocal failure_count, blocked_at
            self._ensure_not_blocked(blocked_at, func_name)
            blocked_at = None
            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                failure_count, blocked_at = self._update_failure_state(exc, failure_count)
                if blocked_at is not None:
                    raise BreakerError(func_name, blocked_at) from exc
                raise
            failure_count = 0
            return result

        return wrapper

    def _ensure_not_blocked(self, blocked_at: datetime | None, func_name: str) -> None:
        if blocked_at is None:
            return
        block_until = blocked_at + timedelta(seconds=self._time_to_recover)
        if datetime.now(UTC) < block_until:
            raise BreakerError(func_name, blocked_at)

    def _update_failure_state(self, exc: Exception, failure_count: int) -> tuple[int, datetime | None]:
        if not isinstance(exc, self._triggers_on):
            return failure_count, None
        failure_count += 1
        if failure_count < self._critical_count:
            return failure_count, None
        return 0, datetime.now(UTC)


circuit_breaker = CircuitBreaker(5, 30, Exception)


# @circuit_breaker
def get_comments(post_id: int) -> Any:
    """
    Получает комментарии к посту

    Args:
        post_id (int): Идентификатор поста

    Returns:
        list[dict[int | str]]: Список комментариев
    """
    response = urlopen(f"https://jsonplaceholder.typicode.com/comments?postId={post_id}")
    return json.loads(response.read())


if __name__ == "__main__":
    comments = get_comments(1)

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

from part4_oop.interfaces import Cache, HasCache, Policy, Storage

K = TypeVar("K")
V = TypeVar("V")


@dataclass
class DictStorage(Storage[K, V]):
    _data: dict[K, V] = field(default_factory=dict, init=False)

    def set(self, key: K, value: V) -> None:
        self._data[key] = value

    def get(self, key: K) -> V | None:
        return self._data.get(key)

    def exists(self, key: K) -> bool:
        return key in self._data

    def remove(self, key: K) -> None:
        self._data.pop(key, None)

    def clear(self) -> None:
        self._data.clear()


@dataclass
class FIFOPolicy(Policy[K]):
    capacity: int = 5
    _order: list[K] = field(default_factory=list, init=False)

    def register_access(self, key: K) -> None:
        if key in self._order:
            return
        self._order.append(key)

    def get_key_to_evict(self) -> K | None:
        if not self._order or len(self._order) <= self.capacity:
            return None
        return self._order[0]

    def remove_key(self, key: K) -> None:
        if key in self._order:
            self._order.remove(key)

    def clear(self) -> None:
        self._order.clear()

    @property
    def has_keys(self) -> bool:
        return bool(self._order)


@dataclass
class LRUPolicy(Policy[K]):
    capacity: int = 5
    _order: list[K] = field(default_factory=list, init=False)

    def register_access(self, key: K) -> None:
        if key in self._order:
            self._order.remove(key)
        self._order.append(key)

    def get_key_to_evict(self) -> K | None:
        if not self._order or len(self._order) <= self.capacity:
            return None
        return self._order[0]

    def remove_key(self, key: K) -> None:
        if key in self._order:
            self._order.remove(key)

    def clear(self) -> None:
        self._order.clear()

    @property
    def has_keys(self) -> bool:
        return bool(self._order)


@dataclass
class LFUPolicy(Policy[K]):
    capacity: int = 5
    _key_counter: dict[K, int] = field(default_factory=dict, init=False)
    _last_accessed: K | None = field(default=None, init=False)

    def register_access(self, key: K) -> None:
        self._last_accessed = key
        self._key_counter[key] = self._key_counter.get(key, 0) + 1

    def get_key_to_evict(self) -> K | None:
        if not self._key_counter or len(self._key_counter) <= self.capacity:
            return None
        if self._last_accessed is None:
            return min(self._key_counter, key=self._key_counter.__getitem__)
        candidates = (key for key in self._key_counter if key != self._last_accessed)
        return min(candidates, key=self._key_counter.__getitem__, default=self._last_accessed)

    def remove_key(self, key: K) -> None:
        self._key_counter.pop(key, None)
        if self._last_accessed == key:
            self._last_accessed = None

    def clear(self) -> None:
        self._key_counter.clear()
        self._last_accessed = None

    @property
    def has_keys(self) -> bool:
        return bool(self._key_counter)


class MIPTCache(Cache[K, V]):
    def __init__(self, storage: Storage[K, V], policy: Policy[K]) -> None:
        self.storage = storage
        self.policy = policy

    def set(self, key: K, value: V) -> None:
        self.storage.set(key, value)
        self.policy.register_access(key)
        self._evict_if_needed()

    def get(self, key: K) -> V | None:
        if not self.storage.exists(key):
            return None
        value = self.storage.get(key)
        self.policy.register_access(key)
        return value

    def exists(self, key: K) -> bool:
        return self.storage.exists(key)

    def remove(self, key: K) -> None:
        if not self.storage.exists(key):
            return
        self.storage.remove(key)
        self.policy.remove_key(key)

    def clear(self) -> None:
        self.storage.clear()
        self.policy.clear()

    def _evict_if_needed(self) -> None:
        key_to_evict = self.policy.get_key_to_evict()
        if key_to_evict is None:
            return
        self.storage.remove(key_to_evict)
        self.policy.remove_key(key_to_evict)


class CachedProperty[V]:
    def __init__(self, func: Callable[..., V]) -> None:
        self._func = func
        self._name: str | None = None

    def __set_name__(self, _owner: type, name: str) -> None:
        self._name = name

    def __get__(self, instance: HasCache[Any, Any] | None, _owner: type) -> V:
        if instance is None:
            return self  # type: ignore[return-value]
        cache_key = self._func.__name__ if self._name is None else self._name
        if instance.cache.exists(cache_key):
            cached_value = instance.cache.get(cache_key)
            return cast("V", cached_value)
        computed_value = self._func(instance)
        instance.cache.set(cache_key, computed_value)
        return computed_value

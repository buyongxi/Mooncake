use hashbrown::{hash_table::Entry, HashTable};
use std::{
    borrow::Borrow,
    hash::{BuildHasher, Hash, RandomState},
};

const LIMIT: usize = 2048 * 7 / 8;
const MAX_DEPTH: u8 = 24;

struct Shard<K, V> {
    depth: u8,
    table: HashTable<(K, V)>,
}
struct Directory<K, V> {
    index: Vec<u32>,
    shards: Vec<Shard<K, V>>,
}
enum Layout<K, V> {
    Single(HashTable<(K, V)>),
    Split(Box<Directory<K, V>>),
}

pub(super) struct ExtendibleMap<K, V> {
    seed: RandomState,
    layout: Layout<K, V>,
    len: usize,
}

impl<K, V> Default for ExtendibleMap<K, V> {
    fn default() -> Self {
        Self {
            seed: RandomState::new(),
            layout: Layout::Single(HashTable::new()),
            len: 0,
        }
    }
}

impl<K, V> Directory<K, V> {
    #[inline]
    fn slot(&self, h: u64) -> usize {
        self.index[(h >> 32) as usize & (self.index.len() - 1)] as usize
    }
}

impl<K: Eq + Hash, V> ExtendibleMap<K, V> {
    #[inline]
    fn at(&self, h: u64) -> &HashTable<(K, V)> {
        match &self.layout {
            Layout::Single(t) => t,
            Layout::Split(d) => &d.shards[d.slot(h)].table,
        }
    }
    #[inline]
    fn at_mut(&mut self, h: u64) -> &mut HashTable<(K, V)> {
        match &mut self.layout {
            Layout::Single(t) => t,
            Layout::Split(d) => {
                let i = d.slot(h);
                &mut d.shards[i].table
            }
        }
    }
    #[inline]
    pub(super) fn get_key_value<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
    {
        let h = self.seed.hash_one(key);
        self.at(h)
            .find(h, |(k, _)| k.borrow() == key)
            .map(|(k, v)| (k, v))
    }
    #[inline]
    pub(super) fn get<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        self.get_key_value(key).map(|x| x.1)
    }
    #[inline]
    pub(super) fn contains_key<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.get(key).is_some()
    }
    #[inline]
    pub(super) fn get_mut<Q: Hash + Eq + ?Sized>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        let h = self.seed.hash_one(key);
        self.at_mut(h)
            .find_mut(h, |(k, _)| k.borrow() == key)
            .map(|x| &mut x.1)
    }
    #[inline]
    pub(super) fn remove<Q: Hash + Eq + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        let h = self.seed.hash_one(key);
        let (_, v) = self
            .at_mut(h)
            .find_entry(h, |(k, _)| k.borrow() == key)
            .ok()?
            .remove()
            .0;
        self.len -= 1;
        Some(v)
    }

    // Split once on an absent key. If even the next bit cannot separate
    // this shard, let the table grow normally; retry at the next doubling.
    #[cold]
    fn split(&mut self, h: u64) {
        if let Layout::Single(t) = &mut self.layout {
            self.layout = Layout::Split(Box::new(Directory {
                index: vec![0],
                shards: vec![Shard {
                    depth: 0,
                    table: std::mem::take(t),
                }],
            }));
        }
        let Layout::Split(d) = &mut self.layout else {
            unreachable!()
        };
        let i = d.slot(h);
        let depth = d.shards[i].depth;
        if depth >= MAX_DEPTH {
            return;
        }
        let bit = 1usize << depth;
        if d.index.len() == bit {
            d.index.extend_from_within(..);
        }
        let mut left = HashTable::with_capacity(LIMIT);
        let mut right = HashTable::with_capacity(LIMIT);
        let seed = &self.seed;
        for pair in d.shards[i].table.drain() {
            let hash = seed.hash_one(&pair.0);
            let target = if (hash >> 32) as usize & bit == 0 {
                &mut left
            } else {
                &mut right
            };
            target.insert_unique(hash, pair, |(k, _)| seed.hash_one(k));
        }
        d.shards[i] = Shard {
            depth: depth + 1,
            table: left,
        };
        let id = d.shards.len() as u32;
        d.shards.push(Shard {
            depth: depth + 1,
            table: right,
        });
        let prefix = ((h >> 32) as usize & (bit - 1)) | bit;
        for slot in d.index[prefix..].iter_mut().step_by(bit * 2) {
            *slot = id;
        }
    }
    #[inline]
    pub(super) fn upsert<T, R>(
        &mut self,
        key: K,
        input: T,
        create: impl FnOnce(T) -> (V, R),
        update: impl FnOnce(&mut V, T) -> R,
    ) -> R {
        let h = self.seed.hash_one(&key);
        let t = self.at(h);
        let n = t.len();
        if n >= LIMIT && n.is_multiple_of(LIMIT) && (n / LIMIT).is_power_of_two() {
            if t.find(h, |(k, _)| *k == key).is_some() {
                return update(
                    &mut self.at_mut(h).find_mut(h, |(k, _)| *k == key).unwrap().1,
                    input,
                );
            }
            self.split(h);
        }
        let seed = &self.seed;
        let t = match &mut self.layout {
            Layout::Single(t) => t,
            Layout::Split(d) => {
                let i = d.slot(h);
                &mut d.shards[i].table
            }
        };
        match t.entry(h, |(k, _)| *k == key, |(k, _)| seed.hash_one(k)) {
            Entry::Occupied(mut e) => update(&mut e.get_mut().1, input),
            Entry::Vacant(e) => {
                let (value, r) = create(input);
                e.insert((key, value));
                self.len += 1;
                r
            }
        }
    }
    pub(super) fn insert(&mut self, k: K, v: V) -> Option<V> {
        self.upsert(
            k,
            v,
            |v| (v, None),
            |slot, v| Some(std::mem::replace(slot, v)),
        )
    }
    pub(super) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        let (single, parts) = match &self.layout {
            Layout::Single(t) => (Some(t), &[][..]),
            Layout::Split(d) => (None, d.shards.as_slice()),
        };
        single
            .into_iter()
            .flat_map(|t| t.iter())
            .chain(parts.iter().flat_map(|s| s.table.iter()))
            .map(|(k, v)| (k, v))
    }
    pub(super) fn len(&self) -> usize {
        self.len
    }
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[cfg(test)]
    pub(super) fn values(&self) -> impl Iterator<Item = &V> {
        self.iter().map(|x| x.1)
    }
}
#[cfg(test)]
impl<K: Hash + Eq, V, Q: Hash + Eq + ?Sized> std::ops::Index<&Q> for ExtendibleMap<K, V>
where
    K: Borrow<Q>,
{
    type Output = V;
    fn index(&self, q: &Q) -> &V {
        self.get(q).unwrap()
    }
}

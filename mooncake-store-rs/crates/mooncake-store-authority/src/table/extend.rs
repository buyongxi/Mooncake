use hashbrown::{hash_table::Entry, HashTable};
use std::{
    borrow::Borrow,
    hash::{BuildHasher, Hash, RandomState},
};

const SHARD_BUCKETS: usize = 1024;
const LIMIT: usize = SHARD_BUCKETS * 7 / 8;
const SPLIT_MIN: usize = LIMIT * 3 / 4;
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

impl<K, V> Layout<K, V> {
    #[inline]
    fn at_mut(&mut self, h: u64) -> &mut HashTable<(K, V)> {
        match self {
            Layout::Single(t) => t,
            Layout::Split(d) => {
                let i = d.slot(h);
                &mut d.shards[i].table
            }
        }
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
        self.layout
            .at_mut(h)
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
            .layout
            .at_mut(h)
            .find_entry(h, |(k, _)| k.borrow() == key)
            .ok()?
            .remove()
            .0;
        self.len -= 1;
        Some(v)
    }

    // Called only for an absent key when the table has no growth budget.
    // capacity() includes the live entries, but excludes unusable tombstones.
    #[cold]
    fn prepare_insert(&mut self, h: u64) {
        let (table, depth) = match &mut self.layout {
            Layout::Single(t) => (t, 0),
            Layout::Split(d) => {
                let i = d.slot(h);
                let s = &mut d.shards[i];
                (&mut s.table, s.depth)
            }
        };
        let n = table.len();
        if table.num_buckets() < SHARD_BUCKETS || n < LIMIT / 2 {
            // Small tables grow normally. Below half full hashbrown can
            // recover tombstones in place, including the pending insertion.
            return;
        }
        let seed = &self.seed;
        if n < SPLIT_MIN {
            // Clear tombstones without doubling the shard. Near the limit,
            // split instead so churn cannot repeatedly rebuild a full table.
            let mut clean = HashTable::with_capacity(LIMIT);
            for pair in table.drain() {
                clean.insert_unique(seed.hash_one(&pair.0), pair, |(k, _)| seed.hash_one(k));
            }
            *table = clean;
            return;
        }
        if depth >= MAX_DEPTH {
            return;
        }

        let bit = 1usize << depth;
        let right_side = |hash: u64| (hash >> 32) as usize & bit != 0;
        // Check existing entries only. Counting the pending key could grow
        // the directory every time that one key is inserted and removed.
        // Usually the first few probes suffice. On a one-sided partition,
        // leave the directory untouched and let hashbrown grow the table.
        let mut sides = table.iter().map(|(key, _)| right_side(seed.hash_one(key)));
        let Some(first) = sides.next() else { return };
        if sides.all(|side| side == first) {
            return;
        }
        let mut left = HashTable::with_capacity(LIMIT);
        let mut right = HashTable::with_capacity(LIMIT);
        for pair in table.drain() {
            let hash = seed.hash_one(&pair.0);
            let target = if right_side(hash) {
                &mut right
            } else {
                &mut left
            };
            target.insert_unique(hash, pair, |(k, _)| seed.hash_one(k));
        }
        *table = left;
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
        d.shards[i].depth += 1;
        if d.index.len() == bit {
            d.index.extend_from_within(..);
        }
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
        let t = self.layout.at_mut(h);
        if t.len() == t.capacity() {
            // entry() reserves before testing equality. A replacement must
            // not rehash a full shard while holding the authority write lock.
            if let Some((_, value)) = t.find_mut(h, |(k, _)| *k == key) {
                return update(value, input);
            }
            self.prepare_insert(h);
            let (value, r) = create(input);
            let seed = &self.seed;
            self.layout
                .at_mut(h)
                .insert_unique(h, (key, value), |(k, _)| seed.hash_one(k));
            self.len += 1;
            return r;
        }
        let seed = &self.seed;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::Hasher;

    #[derive(PartialEq, Eq)]
    struct Colliding(usize);

    impl Hash for Colliding {
        fn hash<H: Hasher>(&self, state: &mut H) {
            state.write_u64(0);
        }
    }

    fn full_cluster() -> ExtendibleMap<Colliding, usize> {
        let mut map = ExtendibleMap::default();
        for i in 0..LIMIT {
            map.insert(Colliding(i), i);
        }
        map
    }

    #[test]
    fn colliding_churn_at_limit_does_not_grow_the_directory() {
        let mut map = full_cluster();
        assert_eq!(map.insert(Colliding(0), 1), Some(0));
        assert!(matches!(map.layout, Layout::Single(_)));
        for i in LIMIT..LIMIT + 100 {
            assert_eq!(map.insert(Colliding(i), i), None);
            assert_eq!(map.remove(&Colliding(i)), Some(i));
            assert!(matches!(map.layout, Layout::Single(_)));
        }
        assert_eq!(map.len(), LIMIT);
        for i in 1..LIMIT {
            assert_eq!(map.get(&Colliding(i)), Some(&i));
        }
    }

    #[test]
    fn exhausted_growth_budget_does_not_resize_on_overwrite() {
        let mut map = full_cluster();
        // Deleting inside a long probe chain leaves tombstones. An entry()
        // reservation here would double the table even for an occupied key.
        for i in 0..LIMIT / 2 {
            map.remove(&Colliding(i));
        }
        let h = map.seed.hash_one(Colliding(LIMIT - 1));
        let t = map.at(h);
        assert_eq!(t.len(), t.capacity());
        let buckets = t.num_buckets();
        assert_eq!(map.insert(Colliding(LIMIT - 1), 7), Some(LIMIT - 1));
        assert_eq!(map.at(h).num_buckets(), buckets);
        assert_eq!(map.at(h).capacity(), LIMIT / 2);
        assert_eq!(map.len(), LIMIT / 2);
        assert_eq!(map.insert(Colliding(LIMIT), 9), None);
        assert_eq!(map.at(h).num_buckets(), buckets);
        assert_eq!(map.get(&Colliding(LIMIT)), Some(&9));
        assert_eq!(map.get(&Colliding(LIMIT - 1)), Some(&7));
    }

    #[test]
    fn churn_keeps_shards_within_the_bucket_limit() {
        for live in [LIMIT * 2 / 5, LIMIT * 13 / 20, LIMIT * 17 / 20] {
            let mut map = ExtendibleMap::default();
            for i in 0..live {
                map.insert(i, i);
            }
            let rounds = LIMIT * 20;
            for i in 0..rounds {
                assert_eq!(map.remove(&i), Some(i));
                assert_eq!(map.insert(i + live, i + live), None);
            }
            assert_eq!(map.len(), live);
            for i in rounds..rounds + live {
                assert_eq!(map.get(&i), Some(&i));
            }
            match &map.layout {
                Layout::Single(t) => assert!(t.num_buckets() <= SHARD_BUCKETS),
                Layout::Split(d) => {
                    assert!(d
                        .shards
                        .iter()
                        .all(|s| s.table.num_buckets() <= SHARD_BUCKETS));
                }
            }
        }
    }

    #[test]
    fn multilevel_splits_preserve_lookup_mutation_and_iteration() {
        let mut map = ExtendibleMap::default();
        let n = 32 * LIMIT + 1;
        for k in 0..n {
            map.insert(k, k);
        }
        for k in 0..n {
            *map.get_mut(&k).unwrap() += 1;
        }
        for k in (0..n).step_by(2) {
            assert_eq!(map.remove(&k), Some(k + 1));
        }
        let mut entries = map.iter().map(|(&k, &v)| (k, v)).collect::<Vec<_>>();
        entries.sort_unstable();
        assert_eq!(map.len(), n / 2);
        assert_eq!(
            entries,
            (1..n).step_by(2).map(|k| (k, k + 1)).collect::<Vec<_>>()
        );
    }
}

use hashbrown::{hash_table::Entry, HashTable};
use std::{
    borrow::Borrow,
    hash::{BuildHasher, Hash, RandomState},
};

const SHARD_BUCKETS: usize = 1024;
const LIMIT: usize = SHARD_BUCKETS * 7 / 8;
const SPLIT_MIN: usize = LIMIT * 3 / 4;
const MAX_SLOTS: usize = 1 << 24;

// Scale a uniform 32-bit hash into any directory size. Doubling the
// directory turns slot i into adjacent slots 2*i and 2*i+1.
#[inline]
fn prefix(hash: u64, count: usize) -> usize {
    // Leave the high tag bits and low bucket bits to hashbrown.
    let bits = (hash >> 24) as u32;
    ((u64::from(bits) * count as u64) >> 32) as usize
}

struct Shard<K, V> {
    // The shard owns one of this many equal ranges of the hash space.
    // It spans index.len() / divisions adjacent directory entries.
    divisions: usize,
    table: HashTable<(K, V)>,
}
struct Directory<K, V> {
    index: Vec<u32>,
    shards: Vec<Shard<K, V>>,
    // Reuse the last drained shard for the next split or tombstone rebuild.
    spare: HashTable<(K, V)>,
}
enum Layout<K, V> {
    Single(HashTable<(K, V)>),
    Split(Box<Directory<K, V>>),
}

pub(super) struct ExtendibleMap<K, V, const ROOTS: usize = 2> {
    seed: RandomState,
    layout: Layout<K, V>,
    len: usize,
}

impl<K, V, const ROOTS: usize> Default for ExtendibleMap<K, V, ROOTS> {
    fn default() -> Self {
        const {
            assert!(ROOTS >= 2 && ROOTS <= MAX_SLOTS);
        }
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
        self.index[prefix(h, self.index.len())] as usize
    }
}

// drain() preserves the allocation. Keep at most one normal-sized spare
// per directory, even if collisions forced a shard to grow beyond its limit.
fn recycle<K, V>(drained: &mut HashTable<(K, V)>, replacement: &mut HashTable<(K, V)>) {
    std::mem::swap(drained, replacement);
    if replacement.num_buckets() != SHARD_BUCKETS {
        *replacement = HashTable::new();
    }
}

impl<K: Hash, V> Directory<K, V> {
    fn from_table(table: &mut HashTable<(K, V)>, seed: &RandomState, roots: usize) -> Self {
        // Leave room for uneven occupancy without reserving a full shard
        // for every root of a small map.
        let mut shards: Vec<_> = (0..roots)
            .map(|_| Shard {
                divisions: roots,
                table: HashTable::with_capacity(LIMIT / (roots / 2)),
            })
            .collect();
        for pair in table.drain() {
            let hash = seed.hash_one(&pair.0);
            shards[prefix(hash, roots)]
                .table
                .insert_unique(hash, pair, |(k, _)| seed.hash_one(k));
        }
        Self {
            index: (0..roots as u32).collect(),
            shards,
            spare: if table.num_buckets() == SHARD_BUCKETS {
                std::mem::take(table)
            } else {
                HashTable::new()
            },
        }
    }

    fn install_split(&mut self, hash: u64, divisions: usize, right: HashTable<(K, V)>) {
        let i = self.slot(hash);
        self.shards[i].divisions *= 2;
        if self.index.len() == divisions {
            // Work backwards to duplicate the directory in place.
            self.index.resize(divisions * 2, 0);
            for k in (0..divisions).rev() {
                let old = self.index[k];
                self.index[2 * k..2 * k + 2].fill(old);
            }
        }
        let id = self.shards.len() as u32;
        self.shards.push(Shard {
            divisions: divisions * 2,
            table: right,
        });
        let width = self.index.len() / divisions;
        let start = prefix(hash, divisions) * width;
        self.index[start + width / 2..start + width].fill(id);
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

impl<K: Eq + Hash, V, const ROOTS: usize> ExtendibleMap<K, V, ROOTS> {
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
    #[cold]
    fn prepare_insert(&mut self, h: u64) {
        let (table, divisions, spare) = match &mut self.layout {
            Layout::Single(t) => (t, 1, None),
            Layout::Split(d) => {
                let i = d.slot(h);
                let s = &mut d.shards[i];
                (&mut s.table, s.divisions, Some(&mut d.spare))
            }
        };
        let n = table.len();
        // Small tables grow normally. Below half full hashbrown can
        // recover tombstones in place, including the pending insertion.
        if table.num_buckets() < SHARD_BUCKETS || n < LIMIT / 2 {
            return;
        }

        let seed = &self.seed;
        if n < SPLIT_MIN {
            // Reclaim tombstones instead of splitting a sparse shard.
            let mut fresh = HashTable::new();
            let clean = spare.unwrap_or(&mut fresh);
            clean.reserve(LIMIT, |(k, _)| seed.hash_one(k));
            for pair in table.drain() {
                clean.insert_unique(seed.hash_one(&pair.0), pair, |(k, _)| seed.hash_one(k));
            }
            recycle(table, clean);
            return;
        }

        let next = if divisions == 1 { ROOTS } else { divisions * 2 };
        if next > MAX_SLOTS {
            return;
        }
        // Only existing entries count. A single key inserted and removed
        // repeatedly must not force the directory to grow on every retry.
        let mut groups = table
            .iter()
            .map(|(key, _)| prefix(seed.hash_one(key), next));
        let Some(first) = groups.next() else { return };
        if groups.all(|group| group == first) {
            return;
        }
        let Some(left) = spare else {
            self.layout = Layout::Split(Box::new(Directory::from_table(table, seed, ROOTS)));
            return;
        };

        left.reserve(LIMIT, |(k, _)| seed.hash_one(k));
        let mut right = HashTable::with_capacity(LIMIT);
        for pair in table.drain() {
            let hash = seed.hash_one(&pair.0);
            let target = if prefix(hash, next) & 1 == 0 {
                &mut *left
            } else {
                &mut right
            };
            target.insert_unique(hash, pair, |(k, _)| seed.hash_one(k));
        }
        recycle(table, left);
        let Layout::Split(d) = &mut self.layout else {
            unreachable!()
        };
        d.install_split(h, divisions, right);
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
impl<K: Hash + Eq, V, Q: Hash + Eq + ?Sized, const ROOTS: usize> std::ops::Index<&Q>
    for ExtendibleMap<K, V, ROOTS>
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
        let mut map = ExtendibleMap::<_, _>::default();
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
            let mut map = ExtendibleMap::<_, _>::default();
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
        check_splits::<2>();
        check_splits::<3>();
        check_splits::<5>();
        check_splits::<7>();
    }

    fn check_splits<const ROOTS: usize>() {
        let mut map = ExtendibleMap::<_, _, ROOTS>::default();
        let n = 32 * LIMIT + 1;
        for k in 0..n {
            map.insert(k, k);
        }
        let Layout::Split(d) = &map.layout else {
            panic!("expected splits")
        };
        assert!(d.spare.is_empty());
        assert_eq!(d.spare.capacity(), LIMIT);
        assert_eq!(d.index.len() % ROOTS, 0);
        for (i, shard) in d.shards.iter().enumerate() {
            let width = d.index.len() / shard.divisions;
            assert_eq!(
                d.index.iter().filter(|&&id| id as usize == i).count(),
                width
            );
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

    #[test]
    fn directory_doubling_preserves_parent_ranges() {
        for roots in [2, 3, 5, 7] {
            for i in 0..=roots {
                let edge = ((i as u64) << 32) / roots as u64;
                for bits in [edge.saturating_sub(1), edge, edge + 1] {
                    let h = bits.min(u64::from(u32::MAX)) << 24;
                    assert!(prefix(h, roots) < roots);
                    assert_eq!(prefix(h, roots * 2) / 2, prefix(h, roots));
                }
            }
        }
    }

    #[test]
    fn oversized_drained_shards_are_not_retained() {
        let mut table = HashTable::<(u32, u32)>::with_capacity(LIMIT * 2);
        let mut scratch = HashTable::with_capacity(LIMIT);
        recycle(&mut table, &mut scratch);
        assert_eq!(table.num_buckets(), SHARD_BUCKETS);
        assert_eq!(scratch.capacity(), 0);
    }
}

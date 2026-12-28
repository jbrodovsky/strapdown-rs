//! A list with a fixed place in memory.

/// Up to `N` items, one after the other. What isn't there is `None` or nothing, and never a panic.
#[derive(Clone, Debug)]
pub(super) struct List<T, const N: usize> {
    /// The items, and then only `None`.
    items: [Option<T>; N],
}

impl<T, const N: usize> Default for List<T, N> {
    fn default() -> Self {
        Self {
            items: [const { None }; N],
        }
    }
}

impl<T, const N: usize> List<T, N> {
    pub(super) fn iter(&self) -> impl Iterator<Item = &T> {
        self.items.iter().map_while(Option::as_ref)
    }

    pub(super) fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.items.iter_mut().map_while(Option::as_mut)
    }

    pub(super) fn get(&self, index: usize) -> Option<&T> {
        self.items.get(index)?.as_ref()
    }

    pub(super) fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.items.get_mut(index)?.as_mut()
    }

    pub(super) fn last(&self) -> Option<&T> {
        self.get(self.len().checked_sub(1)?)
    }

    pub(super) fn last_mut(&mut self) -> Option<&mut T> {
        self.get_mut(self.len().checked_sub(1)?)
    }

    pub(super) fn len(&self) -> usize {
        self.count_first(|_| true)
    }

    pub(super) fn is_full(&self) -> bool {
        self.items.last().is_none_or(Option::is_some)
    }

    /// How many items at the start fit `is_first`. All that fit have to be before all others.
    pub(super) fn count_first(&self, is_first: impl Fn(&T) -> bool) -> usize {
        self.items.partition_point(|item| item.as_ref().is_some_and(&is_first))
    }

    /// Adds an item at the end. If the list is full, it isn't added.
    pub(super) fn push(&mut self, item: T) {
        self.insert(self.len(), item);
    }

    /// Adds an item before the one at `index`, and moves the rest up. If the list is full, the last one is lost.
    pub(super) fn insert(&mut self, index: usize, item: T) {
        let from_there = self.items.get_mut(index..).unwrap_or_default();
        if let Some(last) = from_there.last_mut() {
            *last = Some(item);
            from_there.rotate_right(1);
        }
    }

    /// Takes an item out, and moves the ones after it up.
    pub(super) fn remove(&mut self, index: usize) -> Option<T> {
        let from_there = self.items.get_mut(index..)?;
        let item = from_there.first_mut()?.take();
        from_there.rotate_left(1);
        item
    }

    /// Takes the first `count` items out.
    pub(super) fn remove_first(&mut self, count: usize) {
        let count = count.min(N);
        self.items.iter_mut().take(count).for_each(|item| *item = None);
        self.items.rotate_left(count);
    }

    /// Takes all items but the first `count` out.
    pub(super) fn truncate(&mut self, count: usize) {
        self.items.iter_mut().skip(count).for_each(|item| *item = None);
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::List;

    fn list(items: &[u8]) -> List<u8, 4> {
        let mut list = List::default();
        for item in items {
            list.push(*item);
        }
        list
    }

    fn items(list: &List<u8, 4>) -> Vec<u8> {
        list.iter().copied().collect()
    }

    #[test]
    fn items_keep_their_order() {
        let mut list = list(&[1, 2, 4]);
        assert!(!list.is_full());
        list.insert(2, 3);
        assert_eq!(items(&list), [1, 2, 3, 4]);
        assert!(list.is_full());
        assert_eq!((list.get(1), list.count_first(|item| *item < 3)), (Some(&2), 2));
        assert_eq!(list.remove(1), Some(2));
        assert_eq!((list.get(3), list.len()), (None, 3));
        *list.last_mut().unwrap() = 5;
        list.remove_first(1);
        assert_eq!(items(&list), [3, 5]);
        list.truncate(1);
        assert_eq!(items(&list), [3]);
        list.remove_first(9);
        assert_eq!((list.len(), list.remove(0), list.last_mut()), (0, None, None));
    }

    #[test]
    fn a_full_list_takes_nothing_more_at_its_end() {
        let mut list = list(&[1, 2, 3, 4, 5]);
        assert_eq!(items(&list), [1, 2, 3, 4]);
        list.insert(1, 9);
        assert_eq!(items(&list), [1, 9, 2, 3]);
        assert_eq!(list.remove(7), None);
    }
}

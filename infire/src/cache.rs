#[cfg(feature = "disagg-pd")]
use std::cell::Cell;
use std::cell::RefCell;
use std::rc::Rc;

use fixedbitset::FixedBitSet;

pub struct KVPageManager {
    slot_map: Rc<RefCell<FixedBitSet>>,
    page_map: Rc<RefCell<FixedBitSet>>,
    #[cfg(feature = "disagg-pd")]
    reserved_pages: Rc<Cell<usize>>,
}

#[cfg(feature = "disagg-pd")]
struct KVPageCapacityReservation {
    reserved_pages: Rc<Cell<usize>>,
    page_limit: usize,
    pages: usize,
}

pub struct KVCacheSlot {
    slot: usize,
    slot_map: Rc<RefCell<FixedBitSet>>,
    #[cfg(feature = "disagg-pd")]
    capacity: KVPageCapacityReservation,
}
impl KVCacheSlot {
    pub fn slot(&self) -> u16 {
        self.slot.try_into().unwrap()
    }

    /// Reserves page budget, not pages; dropping the slot releases the reservation.
    #[cfg(feature = "disagg-pd")]
    pub fn reserve_capacity(&mut self, pages: usize) -> bool {
        let capacity = &mut self.capacity;
        let reserved = capacity.reserved_pages.get();
        if capacity.pages != 0 || pages == 0 || pages > capacity.page_limit - reserved {
            return false;
        }
        capacity.reserved_pages.set(reserved + pages);
        capacity.pages = pages;
        true
    }

    #[cfg(feature = "disagg-pd")]
    pub fn has_reserved_capacity(&self) -> bool {
        self.capacity.pages != 0
    }
}

impl Drop for KVCacheSlot {
    fn drop(&mut self) {
        self.slot_map.borrow_mut().set(self.slot, false);
        #[cfg(feature = "disagg-pd")]
        self.capacity
            .reserved_pages
            .set(self.capacity.reserved_pages.get() - self.capacity.pages);
    }
}

pub struct KVCachePage {
    position: usize,
    alignment: usize,
    page_map: Rc<RefCell<FixedBitSet>>,
}

impl KVCachePage {
    pub fn page(&self) -> usize {
        self.position
    }
}

impl Drop for KVCachePage {
    fn drop(&mut self) {
        self.page_map
            .borrow_mut()
            .set_range(self.position..self.position + self.alignment, false);
    }
}

impl KVPageManager {
    pub fn new(max_slots: usize, page_cnt: usize) -> Self {
        Self {
            slot_map: Rc::new(RefCell::new(FixedBitSet::with_capacity(max_slots))),
            page_map: Rc::new(RefCell::new(FixedBitSet::with_capacity(page_cnt))),
            #[cfg(feature = "disagg-pd")]
            reserved_pages: Rc::new(Cell::new(0)),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.slot_map.borrow().is_clear()
    }

    pub fn is_full(&self) -> bool {
        self.slot_map.borrow().is_full() || self.page_map.borrow().is_full()
    }

    pub fn reserve_slot(&mut self) -> Option<KVCacheSlot> {
        let next_available = self.slot_map.borrow().zeroes().next()?;
        self.slot_map.borrow_mut().set(next_available, true);
        Some(KVCacheSlot {
            slot: next_available,
            slot_map: self.slot_map.clone(),
            #[cfg(feature = "disagg-pd")]
            capacity: KVPageCapacityReservation {
                reserved_pages: self.reserved_pages.clone(),
                page_limit: self.page_map.borrow().len(),
                pages: 0,
            },
        })
    }

    pub fn reserve_page_with_alignment(&mut self, alignment: usize) -> Option<KVCachePage> {
        let page_map = &mut *self.page_map.borrow_mut();
        let mut next_available = page_map.zeroes().next()?.next_multiple_of(alignment);

        while next_available + alignment <= page_map.len() {
            if !page_map.contains_any_in_range(next_available..next_available + alignment) {
                page_map.set_range(next_available..next_available + alignment, true);

                return Some(KVCachePage {
                    position: next_available,
                    alignment,
                    page_map: self.page_map.clone(),
                });
            }

            next_available += alignment;
        }

        None
    }

    pub fn pages_avalable(&self) -> usize {
        self.page_map.borrow().count_zeroes(..)
    }

    pub fn total_pages(&self) -> usize {
        self.page_map.borrow().len()
    }
}

use super::*;

/// The different subsets are each partition into three's, first, second
/// and third, each listed once, with its size and the pixels its sums
/// are made from; and the first sixteen partitions' come first.
#[test]
fn the_subsets_are_the_partitions() {
    let table = &SUBSETS_OF;
    let mut masks = [0u16; SUBSETS];
    for at in 0..SUBSETS {
        let listed = usize::from(table.listed[at]);
        let mut pixels = 0u16;
        for &pixel in &table.pixels[at][..listed] {
            pixels |= 1 << pixel;
        }
        assert_eq!(pixels.count_ones() as usize, listed, "pixels listed once");
        let mask = if table.apart[at] { !pixels } else { pixels };
        assert_eq!(mask.count_ones(), u32::from(table.size[at]), "its size");
        assert!(!masks[..at].contains(&mask), "a subset listed once");
        masks[at] = mask;
    }
    for (partition, &[second, third]) in THIRD.iter().enumerate() {
        let of = table.of[partition].map(usize::from);
        assert_eq!(
            [masks[of[0]], masks[of[1]], masks[of[2]]],
            [!(second | third), second, third],
            "partition {partition}"
        );
        assert!(partition >= 16 || of.iter().all(|&at| at < EARLY));
    }
}

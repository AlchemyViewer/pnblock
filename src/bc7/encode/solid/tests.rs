use super::*;

#[test]
fn every_value_of_every_channel_comes_back() {
    // The channels are fitted apart, so every value of each, beside a
    // few of the others, is every case there is.
    for others in [0u8, 1, 127, 128, 254, 255] {
        for value in 0..=255u8 {
            for channel in 0..4 {
                let mut color = [others; 4];
                color[channel] = value;
                let block = block(color);
                assert_eq!(Choice::of(&block), Some(CHOICE));
                let bytes = block.pack().expect("the rule's fields fit mode 5");
                assert_eq!(Block::parse(&bytes), Some(block));
                assert_eq!(block.decode(), [color; 16], "{color:?}");
                assert_eq!(crate::bc7::reference::texels(&bytes), [color; 16]);
            }
        }
    }
}

#[test]
fn the_endpoints_are_one_stored_value_or_neighbours() {
    for value in 0..=255u8 {
        let block = block([value; 4]);
        let [first, second] = block.endpoints[0];
        assert!(first[0].abs_diff(second[0]) <= 1, "{value}");
        assert_eq!(first[3], value);
        assert_eq!(second[3], value);
    }
}

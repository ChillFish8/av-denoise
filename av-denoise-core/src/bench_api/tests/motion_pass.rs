use crate::bench_api::motion_pass::{fine_grid_dims, pass_fields};
use crate::motion::pass::tests::fixtures::{GRAIN_SIGMA, add, fbm_frames, grain};
use crate::testing::test_gpu_client;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 192;
const FRAMES: i32 = 6;
const PAN: (i32, i32) = (3, 2);
/// Blocks this close to a border may follow a clamped vector.
const MARGIN: i32 = 32;
/// The least share of interior blocks whose vector is exact, as the pass's own tests allow.
const MIN_EXACT_SHARE: f32 = 0.99;

#[test]
fn pass_fields_track_a_pan() {
    let shifts: Vec<(i32, i32)> = (0..FRAMES).map(|frame| (PAN.0 * frame, PAN.1 * frame)).collect();
    let pictures = fbm_frames(WIDTH, HEIGHT, &shifts);
    let frames: Vec<Vec<f32>> = pictures
        .iter()
        .zip(40u32..)
        .map(|(picture, seed)| {
            let frame_grain = grain(WIDTH, HEIGHT, GRAIN_SIGMA, 0.0, seed);
            let noisy = add(picture, &frame_grain);
            noisy.samples
        })
        .collect();

    let client = test_gpu_client();
    let centres = pass_fields(&client, WIDTH, HEIGHT, &frames, 2).expect("the pass runs");
    assert_eq!(centres.len(), FRAMES as usize);

    let (blocks_x, blocks_y) = fine_grid_dims(WIDTH, HEIGHT);
    let centre = &centres[3];
    assert_eq!(centre.first, 1);

    let lags: Vec<i32> = centre.lags.iter().map(|fields| fields.lag).collect();
    assert_eq!(lags, vec![-2, -1, 1, 2]);

    for fields in &centre.lags {
        let expected = [PAN.0 * fields.lag, PAN.1 * fields.lag];
        let mut interior = 0;
        let mut exact = 0;

        for block_y in 0..blocks_y as i32 {
            for block_x in 0..blocks_x as i32 {
                let inside_x = (MARGIN..WIDTH as i32 - MARGIN).contains(&(block_x * 4));
                let inside_y = (MARGIN..HEIGHT as i32 - MARGIN).contains(&(block_y * 4));
                if !inside_x || !inside_y {
                    continue;
                }

                let index = 2 * (block_y * blocks_x as i32 + block_x) as usize;
                let vector = [fields.vectors[index], fields.vectors[index + 1]];
                interior += 1;
                exact += usize::from(vector == expected);
            }
        }

        let share = exact as f32 / interior as f32;
        assert!(
            share >= MIN_EXACT_SHARE,
            "lag {} tracks {share} of the pan",
            fields.lag
        );
    }
}

# Putting the dev build on iPhones

There are two ways to install the app:

| | Who it's for | Needs |
| --- | --- | --- |
| **A. Cable install from a Mac** (what we use now) | Anyone whose phone can be plugged into the Mac | A Mac with Xcode, and the phone plugged in once per install |
| **B. TestFlight** (later) | Anyone, including non-technical testers, without touching their phone | A paid Apple Developer account ($99/year), which **we don't have yet** |

**Without a paid account,** builds sign with a free personal team (Morgan's, `QQSDD99C2D`). Apple limits those builds:
- Each install **stops opening after 7 days**. Plug the phone in again and rerun the script to renew it.
- About **3 phones** can be registered at a time.
- The phone must be physically plugged into the Mac to install.

For non-technical peers, that means: bring the phone to the Mac, plug it in, run B's steps, and hand the phone back (first launch needs the "Trust" step below). Once we have a developer account, TestFlight removes all of this.

The app runs entirely on the phone, with no server and no account. Food ID models are built into the app. The phone needs:
- iOS 16 or newer;
- an iPhone XS or newer, because ARKit needs it. LiDAR (Pro models) is optional: it adds a depth cross-check.

---

## A. Cable install from a Mac

This builds a self-contained Release app. It doesn't need Metro and keeps working unplugged. It uses the bundle ID `com.tare.capture.dev`, so it installs next to the TestFlight app without replacing it.

1. **One-time setup:**
   - Install Xcode.
   - Sign in under **Xcode → Settings → Accounts** with your Apple ID.
   - On the phone, turn on **Settings → Privacy & Security → Developer Mode**, which restarts the phone.
2. **Plug the phone in and unlock it.** Tap **Trust** if asked. Then find its ID:
   ```sh
   xcrun devicectl list devices      # copy the phone's UDID
   ```
3. **Build and install,** from `mobile/` (`npm ci` once first):
   ```sh
   TEAM_ID=QQSDD99C2D DEVICE=<UDID> sh scripts/run-device.sh
   ```
   `QQSDD99C2D` is Morgan's free personal team, which is signed in on this Mac. Xcode registers the phone to it automatically. On another Mac, use that person's own team ID.
4. **First launch on a free Apple ID:**
   - The phone may say "Untrusted Developer". Go to **Settings → General → VPN & Device Management**, tap your Apple ID, then **Trust**.
   - Free-account builds stop opening after 7 days. Paid-team builds last a year.

This route only works for phones you can physically plug in. Once there's a developer account, use TestFlight for everyone else.

---

## B. TestFlight (needs a paid Apple Developer account)

### B1. Make a build and upload it (developer, once per update)

From `mobile/`, on the branch you want to ship (for now `feat/gpu-training`, or staging once PR #6 is merged):

```sh
npx eas-cli@latest login        # once; use the Expo account that owns the project (misoverfitting)
npm run testflight              # cloud build, then upload to TestFlight automatically
```

This builds in Expo's cloud from the committed files, so commit first. The build takes about 15–25 min, then Apple processes it for about 5–30 min. You get an email from App Store Connect when it's ready. The first run may ask you to sign in to your Apple developer account so EAS can manage certificates; let it.

### B2. Add testers (developer, once per person)

In [App Store Connect](https://appstoreconnect.apple.com), go to **Apps → Tare Capture → TestFlight**. There are two kinds of testers:

- **Internal testers.** These are people on your Apple developer team (Users and Access). You can have up to 100.
  - They get every build right away, with no Apple review.
  - Best for you and Ilya.
- **External testers** (recommended for everyone else). These are anyone with an email address, and they don't need a developer account.
  1. Under **External Testing**, click **+**, create a group (for example "Food testers") and add the build.
  2. The first build sent to external testers goes through **Beta App Review**. That's usually under a day. Later builds of the same version are often approved automatically.
     - When it asks what to test, say: "Scan a plate of food by circling it with the phone; the app names the food on the device."
     - Sign-in required: **No**.
  3. Then either add testers by email, or turn on **Public Link** and send that link. For non-technical people, the public link is easiest: they tap it and they're in.

To have new builds reach the group automatically, enable automatic distribution on the group, or add each new build to it by hand.

### B3. Install (tester; this is the part to send people)

1. On your iPhone, install **TestFlight** from the App Store. It's free and made by Apple.
2. Open the invite link (or the email invite) **on the iPhone**, and tap **Accept**, then **Install**.
3. Open **Tare Capture**. When it asks for camera access, tap **Allow**.
4. When there's an update, TestFlight notifies you; tap **Update**.

Builds expire after 90 days. A new build resets that.

See [TESTER_GUIDE.md](TESTER_GUIDE.md) for how to scan and send back results. It's written so it can be forwarded as is.

---

## Getting scans back

Each food identification is saved on the phone. To send them:
- **In the app:** tap **Share food scans (N)**, then send the zip by AirDrop, Messages or email, or save it to Files.
- **From the Files app:** they're under **On My iPhone → Tare Capture → FoodScans**.

Unzip them anywhere. Each folder has the photo, the outlines the app drew, what it guessed and each item's size (`scan.json`), and any fixes the person made (`corrections.json`).

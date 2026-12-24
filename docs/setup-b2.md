# Set up Backblaze B2

This sample needs two private buckets in the same region, a **source** bucket for the footage,
labels and releases, and a **recipient** bucket that stands in for your customer's, plus one
application key for each. Backblaze's docs cover the generic steps:
[Create and Manage Buckets](https://www.backblaze.com/docs/cloud-storage-create-and-manage-buckets),
[Create and Manage App Keys](https://www.backblaze.com/docs/cloud-storage-create-and-manage-app-keys)
and [Install the B2 Command-Line Tool](https://www.backblaze.com/docs/cloud-storage-command-line-tools).

Set the root prefix for this sample's objects before creating the keys, and export it again in
each new terminal:

```bash
export B2_SAMPLE_ROOT=ray-data-b2-batch-inference/my-first-run/
```

**Keys work only for the root prefix they were created for.** If you change `B2_SAMPLE_ROOT`,
B2 refuses the sample's requests with `AccessDenied`: create new keys for the new value.

Below, `<source-bucket>` and `<recipient-bucket>` are your bucket names.

## Keys

| Variables | Bucket | Capabilities | File name prefix | Used for |
|---|---|---|---|---|
| `B2_APPLICATION_KEY_ID`, `B2_APPLICATION_KEY` | `<source-bucket>` | `listFiles`, `readFiles`, `writeFiles`, `deleteFiles` | `$B2_SAMPLE_ROOT` | Uploading clips, Ray Data reads and Parquet writes, releases, receipts, cleanup |
| `B2_APPLICATION_KEY_ID_2`, `B2_APPLICATION_KEY_2` | `<recipient-bucket>` | `listFiles`, `readFiles`, `writeFiles`, `deleteFiles` | `${B2_SAMPLE_ROOT}deliveries/` | Writing each delivery and reading it back to verify checksums, cleanup |

Copy `.env.example` to `.env` and set each row's variables to the key ID and secret, plus
`B2_BUCKET_NAME` (the source bucket), `B2_BUCKET_NAME_2` (the recipient bucket) and `B2_REGION`
(the part of the buckets' Endpoint between `s3.` and `.backblazeb2.com`, for example
`us-west-004`). Both buckets must show the same Endpoint.

The delivery key is restricted to the recipient bucket, so it cannot list or read the source
bucket: each delivery tests that and records the result in its receipt.

## Web console

Create both buckets as **Private**, in the same region. Then, for each key, open Application
Keys, click Add a New Application Key and fill in:

### ray-video-labels-source

| Field | Value |
|---|---|
| App key name | `ray-video-labels-source` |
| Allow Access to Bucket(s) | `<source-bucket>` |
| Allow List All Bucket Names | off |
| Access type | Read and Write |
| File name prefix | your `B2_SAMPLE_ROOT` value, for example `ray-data-b2-batch-inference/my-first-run/` |
| Duration (seconds) | optional: the key expires after it |

### ray-video-labels-delivery

| Field | Value |
|---|---|
| App key name | `ray-video-labels-delivery` |
| Allow Access to Bucket(s) | `<recipient-bucket>` |
| Allow List All Bucket Names | off |
| Access type | Read and Write |
| File name prefix | your `B2_SAMPLE_ROOT` value followed by `deliveries/`, for example `ray-data-b2-batch-inference/my-first-run/deliveries/` |
| Duration (seconds) | optional: the key expires after it |

Click Create New Key and copy the key ID and the secret right away: the console shows the
secret only once.

Backblaze's docs do not say which capabilities each access type grants, and Read and Write
grants more than the table lists. For exactly the capabilities above, create the keys with the
CLI below. Check a console-made key with `b2 key list --long` and recreate with the CLI any key
that does not match the table.

## B2 CLI

Authorize the CLI with your master application key, once, for this setup only; the sample
itself uses only the keys above. In the web console, under B2 Cloud Storage, click Application
Keys: the Master Application Key section has the Generate New Master Application Key button.
The console shows the master key only when it is generated, so use the key ID and key you
saved. **Generating a new master key invalidates the previous one**, so anything still using
the old one stops working.

Run these where `B2_APPLICATION_KEY_ID` and `B2_APPLICATION_KEY` are unset (a new terminal,
not one that loaded this sample's `.env`): the `b2` CLI reads the same variables and would
silently act with the sample's narrow key.

`b2 account authorize` prompts for the key ID and key, which keeps them out of shell history:

```bash
b2 account authorize
```

Create the two buckets, once:

```bash
b2 bucket create <source-bucket> allPrivate
b2 bucket create <recipient-bucket> allPrivate
```

Then create each key. Each command prints the key ID and the secret, shown only once: copy
both into `.env` right away.

The source key, for the footage, labels and releases:

```bash
b2 key create --bucket <source-bucket> --name-prefix "$B2_SAMPLE_ROOT" ray-video-labels-source listFiles,readFiles,writeFiles,deleteFiles
```

The delivery key, for the recipient bucket's delivery prefix only:

```bash
b2 key create --bucket <recipient-bucket> --name-prefix "${B2_SAMPLE_ROOT}deliveries/" ray-video-labels-delivery listFiles,readFiles,writeFiles,deleteFiles
```

`b2 key list --long` shows each key's bucket, prefix and capabilities. When setup is done,
`b2 account clear` removes the cached authorization, so the master key is no longer stored on
this machine.

## If it does not work

| What you see | Likely cause | What to do |
|---|---|---|
| `B2 refused access to prefix '...'` with `AccessDenied` (HTTP 403), exit code 4 | The prefix the sample uses is not the root the key was created for, `B2_SAMPLE_ROOT` is not exported in this terminal, or the message names the delivery key and the delivery prefix is not `${B2_SAMPLE_ROOT}deliveries/` | Compare `echo "$B2_SAMPLE_ROOT"` with the prefixes `b2 key list --long` shows; pass the root the keys were made for, or create new keys for the new value |
| `B2 rejected the ... key itself`, naming `InvalidAccessKeyId` or `SignatureDoesNotMatch`, exit code 4 | In `.env`, a key ID and its secret are swapped, mistyped or from different keys | Copy both values again; if the secret is lost, create the key again, since B2 shows it only once |
| `Missing B2_...`, exit code 2 | `.env` is not filled in, or the command runs from a folder without it | Copy `.env.example` to `.env`, fill in every variable, and run from that folder |
| `The recipient bucket does not exist (NoSuchBucket)` | `B2_BUCKET_NAME_2` is wrong, or the recipient bucket is in another region than `B2_REGION` | Check the name, and that both buckets show the same Endpoint |
| `deliver` stops with "The delivery key is not isolated from the source bucket" | The delivery key can list or read the source bucket | Create the delivery key again with `--bucket <recipient-bucket>`, as above |
| The `b2` CLI is refused, or acts with an unexpected key | `B2_APPLICATION_KEY_ID` and `B2_APPLICATION_KEY` are exported in this shell, and the CLI uses them instead of the master key | Open a new terminal, or run `unset B2_APPLICATION_KEY_ID B2_APPLICATION_KEY`, then `b2 account authorize` again |
| `no such file or directory` after pasting a command | A placeholder such as `<source-bucket>` was pasted without your value | Replace every `<...>` with your own value |

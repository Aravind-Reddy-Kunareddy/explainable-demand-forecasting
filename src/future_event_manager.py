
import streamlit as st
import pandas as pd


def get_future_events():

    st.subheader("Future Event Management")

    uploaded_file = st.file_uploader(
        "Upload Future Events CSV",
        type=["csv"],
        key="future_events_upload"
    )

    uploaded_events = pd.DataFrame(
        columns=["date", "event_name"]
    )

    if uploaded_file is not None:
        try:
            uploaded_events = pd.read_csv(uploaded_file)

            required_columns = {"date", "event_name"}

            if not required_columns.issubset(uploaded_events.columns):
                st.error(
                    "CSV must contain date and event_name columns."
                )
                uploaded_events = pd.DataFrame(
                    columns=["date", "event_name"]
                )
            else:
                uploaded_events["date"] = pd.to_datetime(
                    uploaded_events["date"],
                    errors="coerce"
                ).dt.normalize()

                uploaded_events["event_name"] = (
                    uploaded_events["event_name"].astype(str).str.strip()
                )

                uploaded_events = uploaded_events.dropna(
                    subset=["date"]
                )

                uploaded_events = uploaded_events[
                    uploaded_events["event_name"] != ""
                ]

                st.success(
                    f"{len(uploaded_events)} events uploaded."
                )

        except Exception as e:
            st.error(f"Unable to read CSV: {e}")

    st.divider()
    st.markdown("**Add Event Manually**")

    if "manual_future_events" not in st.session_state:
        st.session_state.manual_future_events = []

    event_date = st.date_input(
        "Event Date",
        key="manual_event_date"
    )

    event_name = st.text_input(
        "Event Name",
        placeholder="Example: Christmas Promotion",
        key="manual_event_name"
    )

    if st.button("Add Event"):
        if event_name.strip():
            st.session_state.manual_future_events.append({
                "date": pd.Timestamp(event_date),
                "event_name": event_name.strip()
            })
            st.success("Event added successfully!")
        else:
            st.warning("Please enter an event name.")

    manual_events = pd.DataFrame(
        st.session_state.manual_future_events,
        columns=["date", "event_name"]
    )

    if not manual_events.empty:
        st.write("Manually Added Events")
        st.dataframe(manual_events, use_container_width=True)

    # Combine uploaded and manually entered events
    future_events = pd.concat(
        [uploaded_events, manual_events],
        ignore_index=True
    )

    if not future_events.empty:
        future_events["date"] = pd.to_datetime(
            future_events["date"]
        ).dt.normalize()

        future_events = (
            future_events
            .drop_duplicates(
                subset=["date", "event_name"]
            )
            .sort_values("date")
            .reset_index(drop=True)
        )

        st.write("Combined Future Events")
        st.dataframe(future_events, use_container_width=True)

    return future_events
